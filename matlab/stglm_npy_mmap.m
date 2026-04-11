function [data, info] = stglm_npy_mmap(filename, mode)
%STGLM_NPY_MMAP Memory-map a float64 NumPy .npy file without reordering bytes.
%   [DATA, INFO] = STGLM_NPY_MMAP(FILENAME)
%   [DATA, INFO] = STGLM_NPY_MMAP(FILENAME, MODE)

if nargin < 2 || isempty(mode)
    mode = 'r';
end

info = stglm_parse_npy_header(filename);
if info.fortran_order
    error('stglm_npy_mmap:order', 'Only C-order .npy files are supported.');
end
if ~strcmp(info.descr, '<f8')
    error('stglm_npy_mmap:dtype', 'Only float64 .npy files are supported.');
end

matlabShape = fliplr(info.shape);
isWritable = strcmpi(mode, 'r+');
map = memmapfile(filename, ...
    'Offset', info.data_offset, ...
    'Writable', isWritable, ...
    'Format', {'double', matlabShape, 'data'});

data = map.Data.data;
info.raw_shape = info.shape;
info.matlab_shape = matlabShape;
info.map = map;
