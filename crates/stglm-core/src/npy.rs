use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use crate::error::StglmError;

#[cfg(not(target_endian = "little"))]
compile_error!("stglm-core .npy writer assumes little-endian float64 payloads");

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Minimal single-writer `.npy` writer for incremental slab output.
///
/// On Unix, payload writes use positioned `pwrite`-style I/O via `write_all_at`,
/// so concurrent writers can safely target disjoint byte ranges through
/// independent file descriptors. Non-Unix targets fall back to `seek` + write
/// and remain single-writer only.
pub struct NpyWriter {
    path: PathBuf,
    file: std::fs::File,
    payload_offset: u64,
}

impl NpyWriter {
    pub fn create_f64<P: AsRef<Path>>(path: P, shape: &[usize]) -> Result<Self, StglmError> {
        let path_buf = path.as_ref().to_path_buf();
        let header = build_header("<f8", shape, false)?;
        let element_count = shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "npy shape",
                expected: "non-overflowing element count".to_string(),
                actual: format!("shape {shape:?} overflows"),
            })?;
        let payload_len = element_count
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "npy payload",
                expected: "non-overflowing byte count".to_string(),
                actual: format!("{element_count} float64 values overflow"),
            })?;
        let total_len =
            header
                .len()
                .checked_add(payload_len)
                .ok_or_else(|| StglmError::ShapeMismatch {
                    name: "npy file",
                    expected: "non-overflowing header + payload length".to_string(),
                    actual: format!("{} + {} overflows", header.len(), payload_len),
                })?;

        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path_buf)
            .map_err(|err| io_error(&path_buf, err))?;
        file.write_all(&header)
            .map_err(|err| io_error(&path_buf, err))?;
        file.set_len(total_len as u64)
            .map_err(|err| io_error(&path_buf, err))?;

        Ok(Self {
            path: path_buf,
            file,
            payload_offset: header.len() as u64,
        })
    }

    pub fn reopen(path: &Path, payload_offset: u64) -> Result<Self, StglmError> {
        let file = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|err| io_error(path, err))?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            payload_offset,
        })
    }

    pub fn write_f64_values(
        &mut self,
        value_offset: usize,
        values: &[f64],
    ) -> Result<(), StglmError> {
        let byte_offset = value_offset
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "npy write",
                expected: "non-overflowing byte offset".to_string(),
                actual: format!("{value_offset} values overflow"),
            })?;
        let start = self.payload_offset + byte_offset as u64;
        write_all_at(&self.file, &self.path, start, f64_slice_as_bytes(values))
    }

    pub fn flush(&mut self) -> Result<(), StglmError> {
        self.file.flush().map_err(|err| io_error(&self.path, err))?;
        self.file
            .sync_data()
            .map_err(|err| io_error(&self.path, err))
    }

    pub fn payload_offset(&self) -> u64 {
        self.payload_offset
    }
}

fn build_header(descr: &str, shape: &[usize], fortran_order: bool) -> Result<Vec<u8>, StglmError> {
    let dict = format!(
        "{{'descr': '{descr}', 'fortran_order': {}, 'shape': {}, }}",
        if fortran_order { "True" } else { "False" },
        format_shape(shape)
    );

    let v1_preamble = 10usize;
    let v1_padding = header_padding(v1_preamble, dict.len());
    let v1_header_len = dict.len() + v1_padding + 1;
    if u16::try_from(v1_header_len).is_ok() {
        let mut header = Vec::with_capacity(v1_preamble + v1_header_len);
        header.extend_from_slice(NPY_MAGIC);
        header.push(1);
        header.push(0);
        header.extend_from_slice(&(v1_header_len as u16).to_le_bytes());
        header.extend_from_slice(dict.as_bytes());
        header.extend(std::iter::repeat(b' ').take(v1_padding));
        header.push(b'\n');
        return Ok(header);
    }

    let v2_preamble = 12usize;
    let v2_padding = header_padding(v2_preamble, dict.len());
    let v2_header_len = dict.len() + v2_padding + 1;
    let header_len_u32 = u32::try_from(v2_header_len).map_err(|_| StglmError::ShapeMismatch {
        name: "npy header",
        expected: "header length that fits .npy v2.0".to_string(),
        actual: format!("{v2_header_len} bytes"),
    })?;

    let mut header = Vec::with_capacity(v2_preamble + v2_header_len);
    header.extend_from_slice(NPY_MAGIC);
    header.push(2);
    header.push(0);
    header.extend_from_slice(&header_len_u32.to_le_bytes());
    header.extend_from_slice(dict.as_bytes());
    header.extend(std::iter::repeat(b' ').take(v2_padding));
    header.push(b'\n');
    Ok(header)
}

fn format_shape(shape: &[usize]) -> String {
    match shape {
        [] => "()".to_string(),
        [single] => format!("({},)", single),
        _ => {
            let joined = shape
                .iter()
                .map(|dim| dim.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!("({joined})")
        }
    }
}

fn header_padding(preamble_len: usize, dict_len: usize) -> usize {
    (16 - ((preamble_len + dict_len + 1) % 16)) % 16
}

fn io_error(path: &Path, err: std::io::Error) -> StglmError {
    StglmError::Io {
        path: path.display().to_string(),
        reason: err.to_string(),
    }
}

#[cfg(unix)]
fn write_all_at(
    file: &std::fs::File,
    path: &Path,
    mut offset: u64,
    mut bytes: &[u8],
) -> Result<(), StglmError> {
    while !bytes.is_empty() {
        let written = file
            .write_at(bytes, offset)
            .map_err(|err| io_error(path, err))?;
        if written == 0 {
            return Err(StglmError::Io {
                path: path.display().to_string(),
                reason: "positioned write returned 0 bytes".to_string(),
            });
        }
        offset += written as u64;
        bytes = &bytes[written..];
    }
    Ok(())
}

#[cfg(not(unix))]
fn write_all_at(
    file: &std::fs::File,
    path: &Path,
    offset: u64,
    bytes: &[u8],
) -> Result<(), StglmError> {
    use std::io::{Seek, SeekFrom};

    let mut file = file;
    file.seek(SeekFrom::Start(offset))
        .map_err(|err| io_error(path, err))?;
    file.write_all(bytes).map_err(|err| io_error(path, err))
}

fn f64_slice_as_bytes(values: &[f64]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}
