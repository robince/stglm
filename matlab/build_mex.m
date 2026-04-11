function build_mex()
root = fileparts(fileparts(mfilename('fullpath')));
releaseDir = fullfile(root, 'target', 'release');
includeDir = fullfile(root, 'crates', 'stglm-ffi', 'include');
sourceFile = fullfile(root, 'matlab', 'src', 'stglm_fit_mex.cpp');
permSourceFile = fullfile(root, 'matlab', 'src', 'stglm_perm_mex.cpp');
openblasLibDir = findOpenBlasLibDir();
cargoExe = findCargoExecutable();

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

status = system(sprintf('"%s" rustc -p stglm-ffi --release -- --crate-type staticlib', cargoExe));
if status ~= 0
    error('build_mex:cargoFailed', 'cargo rustc failed with status %d using %s.', status, cargoExe);
end

libFile = findStaticLibrary(releaseDir);
if strlength(libFile) == 0
    error('build_mex:missingLibrary', 'Could not find stglm_ffi static library under %s.', releaseDir);
end

baseMexArgs = { ...
    'LINKEXPORTCPP=', ...
    '-R2018a', ...
    '-outdir', fullfile(root, 'matlab'), ...
    ['-I', includeDir], ...
    char(libFile), ...
    ['-L', char(openblasLibDir)], ...
    '-lopenblas' ...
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

function libDir = findOpenBlasLibDir()
openblasRoot = getenv('OPENBLAS_DIR');
if ~isempty(openblasRoot) && isfolder(openblasRoot)
    candidate = fullfile(openblasRoot, 'lib');
    if isfolder(candidate) && hasOpenBlasLibraryFiles(candidate)
        libDir = string(candidate);
        return;
    end
    if hasOpenBlasLibraryFiles(openblasRoot)
        libDir = string(openblasRoot);
        return;
    end
end

configuredLibDir = getenv('OPENBLAS_LIB_DIR');
if ~isempty(configuredLibDir) && isfolder(configuredLibDir) && hasOpenBlasLibraryFiles(configuredLibDir)
    libDir = string(configuredLibDir);
    return;
end

if ispc
    userProfile = getenv('USERPROFILE');
    candidates = {
        fullfile(userProfile, 'scoop', 'apps', 'openblas', 'current', 'lib')
        fullfile(userProfile, 'vcpkg', 'installed', 'x64-windows', 'lib')
        'C:\OpenBLAS\lib'
        'C:\msys64\mingw64\lib'
    };
elseif ismac
    candidates = {
        '/opt/homebrew/opt/openblas/lib'
        '/usr/local/opt/openblas/lib'
    };
else
    candidates = {
        '/usr/local/lib'
        '/usr/lib/x86_64-linux-gnu'
        '/usr/lib64'
    };
end

for idx = 1:numel(candidates)
    if isfolder(candidates{idx}) && hasOpenBlasLibraryFiles(candidates{idx})
        libDir = string(candidates{idx});
        return;
    end
end

error('build_mex:missingOpenBlas', ...
    ['Could not locate OpenBLAS library directory. Set OPENBLAS_DIR to the OpenBLAS root ', ...
     '(or OPENBLAS_LIB_DIR to the directory containing the OpenBLAS library files).']);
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

function yes = hasOpenBlasLibraryFiles(libDir)
if ~isfolder(libDir)
    yes = false;
    return;
end

entries = dir(fullfile(libDir, '*openblas*'));
entries = entries(~[entries.isdir]);
yes = ~isempty(entries);
end
