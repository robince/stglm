function info = stglm_parse_npy_header(filename)
%STGLM_PARSE_NPY_HEADER Parse minimal metadata from a NumPy .npy file.

fid = fopen(filename, 'r');
if fid < 0
    error('stglm_parse_npy_header:open', 'Unable to open %s.', filename);
end
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>

magic = fread(fid, 6, '*uint8')';
if ~isequal(magic, uint8([147, 78, 85, 77, 80, 89]))
    error('stglm_parse_npy_header:magic', 'File %s is not a .npy file.', filename);
end

version = fread(fid, 2, '*uint8')';
if numel(version) ~= 2
    error('stglm_parse_npy_header:version', 'File %s has a truncated .npy header.', filename);
end

if isequal(version, uint8([1, 0]))
    headerLength = double(fread(fid, 1, '*uint16'));
elseif isequal(version, uint8([2, 0]))
    headerLength = double(fread(fid, 1, '*uint32'));
else
    error('stglm_parse_npy_header:version', 'Unsupported .npy version %d.%d.', version(1), version(2));
end

headerBytes = fread(fid, headerLength, '*uint8')';
header = native2unicode(headerBytes, 'US-ASCII');

descrTokens = regexp(header, '''descr'':\s*''([^'']+)''', 'tokens', 'once');
orderTokens = regexp(header, '''fortran_order'':\s*(True|False)', 'tokens', 'once');
shapeTokens = regexp(header, '''shape'':\s*\(([^)]*)\)', 'tokens', 'once');
if isempty(descrTokens) || isempty(orderTokens) || isempty(shapeTokens)
    error('stglm_parse_npy_header:format', 'Unable to parse the .npy header for %s.', filename);
end

shapeParts = strtrim(strsplit(strtrim(shapeTokens{1}), ','));
shape = [];
for idx = 1:numel(shapeParts)
    if strlength(shapeParts{idx}) == 0
        continue;
    end
    shape(end + 1) = str2double(shapeParts{idx}); %#ok<AGROW>
end

info = struct();
info.filename = filename;
info.version = double(version);
info.descr = descrTokens{1};
info.fortran_order = strcmp(orderTokens{1}, 'True');
info.shape = double(shape);
info.data_offset = ftell(fid);
