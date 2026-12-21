function build_mex()
root = fileparts(fileparts(mfilename('fullpath')));
releaseDir = fullfile(root, 'target', 'release');
includeDir = fullfile(root, 'crates', 'stglm-ffi', 'include');
sourceFile = fullfile(root, 'matlab', 'src', 'stglm_fit_mex.cpp');
permSourceFile = fullfile(root, 'matlab', 'src', 'stglm_perm_mex.cpp');
cargoExe = findCargoExecutable();

% Build the Rust library using MATLAB's own BLAS/LAPACK (libmwblas,
% libmwlapack) instead of OpenBLAS. This avoids BLAS symbol conflicts
% that cause crashes when OpenBLAS coexists with MATLAB's MKL.
setenv('STGLM_MATLAB_BLAS', '1');
restoreMatlabBlas = onCleanup(@() setenv('STGLM_MATLAB_BLAS', ''));  %#ok<NASGU>

if ~isfile(sourceFile)
    error('build_mex:missingSources', 'Expected MEX source at %s.', sourceFile);
end
if ~isfile(permSourceFile)
    error('build_mex:missingSources', 'Expected MEX source at %s.', permSourceFile);
end

originalDir = pwd();
cleanup = onCleanup(@() cd(originalDir));
cd(root);

if ismac
    % rustc fails if MACOSX_DEPLOYMENT_TARGET is set to an empty string.
    macosDeploymentTarget = '15.0';
    originalDeploymentTarget = getenv('MACOSX_DEPLOYMENT_TARGET');
    restoreDeploymentTarget = onCleanup(@() setenv('MACOSX_DEPLOYMENT_TARGET', originalDeploymentTarget)); %#ok<NASGU>
    if isempty(strtrim(originalDeploymentTarget))
        setenv('MACOSX_DEPLOYMENT_TARGET', macosDeploymentTarget);
    end
end

% Pass --crate-type to cargo itself, not to rustc after `--`, so that cargo
% puts the library in target/release. Newer cargo versions no longer write
% intermediate outputs to target/release/deps.
status = system(sprintf('"%s" rustc -p stglm-ffi --release --crate-type staticlib', cargoExe));
if status ~= 0
    error('build_mex:cargoFailed', 'cargo rustc failed with status %d using %s.', status, cargoExe);
end

libFile = findStaticLibrary(releaseDir);
if strlength(libFile) == 0
    error('build_mex:missingLibrary', 'Could not find stglm_ffi static library under %s.', releaseDir);
end

% Link against MATLAB's own BLAS/LAPACK instead of OpenBLAS.
% With STGLM_MATLAB_BLAS the Rust code calls Fortran LAPACK symbols
% (dgeqp3_, dormqr_, dorgqr_) and cblas_dgemm directly — all resolved
% from libmwblas and libmwlapack at link time.
baseMexArgs = { ...
    'LINKEXPORTCPP=', ...
    '-R2018a', ...
    '-outdir', fullfile(root, 'matlab'), ...
    ['-I', includeDir], ...
    char(libFile), ...
    '-lmwblas', ...
    '-lmwlapack' ...
};

if ismac
    baseMexArgs = [
        baseMexArgs(1:2), ...
        { ...
            ['CXXFLAGS=$CXXFLAGS -mmacosx-version-min=', macosDeploymentTarget], ...
            ['LDFLAGS=$LDFLAGS -mmacosx-version-min=', macosDeploymentTarget] ...
        }, ...
        baseMexArgs(3:end) ...
    ];
end

mex(baseMexArgs{:}, '-output', 'stglm_fit_mex', sourceFile);
mex(baseMexArgs{:}, '-output', 'stglm_perm_mex', permSourceFile);
end

function libFile = findStaticLibrary(releaseDir)
patterns = {
    fullfile(releaseDir, 'libstglm_ffi*.a')
    fullfile(releaseDir, 'stglm_ffi*.lib')
    fullfile(releaseDir, 'libstglm_ffi*.lib')
    fullfile(releaseDir, 'deps', 'libstglm_ffi*.a')
    fullfile(releaseDir, 'deps', 'stglm_ffi*.lib')
    fullfile(releaseDir, 'deps', 'libstglm_ffi*.lib')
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

function cargoExe = findCargoExecutable()
configured = getenv('CARGO');
if ~isempty(configured) && isfile(configured)
    cargoExe = string(configured);
    return;
end

if ispc
    homeDir = getenv('USERPROFILE');
    candidates = {
        fullfile(homeDir, '.cargo', 'bin', 'cargo.exe')
        fullfile(homeDir, '.cargo', 'bin', 'cargo')
    };
else
    homeDir = getenv('HOME');
    candidates = {
        fullfile(homeDir, '.cargo', 'bin', 'cargo')
        '/opt/homebrew/bin/cargo'
        '/usr/local/bin/cargo'
    };
end

for idx = 1:numel(candidates)
    if isfile(candidates{idx})
        cargoExe = string(candidates{idx});
        return;
    end
end

if ispc
    [status, resolved] = system('where cargo');
else
    [status, resolved] = system('command -v cargo');
end
if status == 0
    resolvedLines = strsplit(strtrim(resolved), newline);
    if ~isempty(resolvedLines) && ~isempty(resolvedLines{1})
        cargoExe = string(strtrim(resolvedLines{1}));
        return;
    end
end

error('build_mex:missingCargo', ...
    ['Could not locate cargo. Set the CARGO environment variable or install Rust so ', ...
     'cargo is available at ~/.cargo/bin/cargo or a standard system path.']);
end
