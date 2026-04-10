function build_mex()
root = fileparts(fileparts(mfilename('fullpath')));
releaseDir = fullfile(root, 'target', 'release');
includeDir = fullfile(root, 'crates', 'stglm-ffi', 'include');
sourceFile = fullfile(root, 'matlab', 'src', 'stglm_fit_mex.cpp');
openblasLibDir = findOpenBlasLibDir();

if ~isfile(sourceFile)
    error('build_mex:missingSources', 'Expected MEX source at %s.', sourceFile);
end

originalDir = pwd();
cleanup = onCleanup(@() cd(originalDir));
cd(root);

status = system('cargo rustc -p stglm-ffi --release -- --crate-type staticlib');
if status ~= 0
    error('build_mex:cargoFailed', 'cargo rustc failed with status %d.', status);
end

libFile = findStaticLibrary(releaseDir);
if strlength(libFile) == 0
    error('build_mex:missingLibrary', 'Could not find libstglm_ffi static library under %s.', releaseDir);
end

mex( ...
    'LINKEXPORTCPP=', ...
    '-R2018a', ...
    '-outdir', fullfile(root, 'matlab'), ...
    '-output', 'stglm_fit_mex', ...
    ['-I', includeDir], ...
    sourceFile, ...
    char(libFile), ...
    ['-L', char(openblasLibDir)], ...
    '-lopenblas');
end

function libFile = findStaticLibrary(releaseDir)
patterns = {
    fullfile(releaseDir, 'libstglm_ffi*.a')
    fullfile(releaseDir, 'deps', 'libstglm_ffi*.a')
};

for idx = 1:numel(patterns)
    matches = dir(patterns{idx});
    if ~isempty(matches)
        [~, newest] = max([matches.datenum]);
        libFile = string(fullfile(matches(newest).folder, matches(newest).name));
        return;
    end
end

libFile = "";
end

function libDir = findOpenBlasLibDir()
openblasRoot = getenv('OPENBLAS_DIR');
if ~isempty(openblasRoot)
    candidate = fullfile(openblasRoot, 'lib');
    if isfolder(candidate)
        libDir = string(candidate);
        return;
    end
end

candidates = {
    '/opt/homebrew/opt/openblas/lib'
    '/usr/local/opt/openblas/lib'
};

for idx = 1:numel(candidates)
    if isfolder(candidates{idx})
        libDir = string(candidates{idx});
        return;
    end
end

error('build_mex:missingOpenBlas', 'Could not locate OpenBLAS library directory.');
end
