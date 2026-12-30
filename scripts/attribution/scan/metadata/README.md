# Dependency Patterns

This directory contains pattern definitions for dependency detection in the TensorRT-LLM C++ dependency scanner.

## Quick Start

After running the scanner, check `scan_output/unknown.yml` for unmapped artifacts, then add patterns here.

## Structure

Each `.yml` file represents one or more dependencies:

```
metadata/
├── _template.yml       # Template for new dependencies
├── _schema.yml         # JSON schema for validation
├── cuda.yml            # CUDA packages (container-installed)
├── pytorch.yml         # PyTorch (container-installed)
├── tensorrt.yml        # TensorRT (container-installed)
├── cpython.yml         # Python interpreter (container-installed)
├── nvshmem.yml         # NVSHMEM (fetched)
└── nixl.yml            # NIXL (container-installed)
```

**Note:** Most dependencies are resolved automatically via:
- **dpkg-query**: System packages (libc, libzmq, openmpi, etc.)
- **fetch_content.json**: FetchContent dependencies (cutlass, xgrammar, etc.)
- **Vendor inference**: Vendored code in `third-party/`, `_deps/`, etc.

A YAML pattern is necessary for a file that these rules do not name correctly. Examples are a container-installed
package that dpkg does not manage and a part of a fetched source with a name of its own. `tensorrt-llm.yml` gives
the name `tensorrt-llm` to first-party directories that the scan code does not name. Code from a different project
in a first-party directory needs an entry of its own (see "Code from a different project in a first-party
directory").

## File Formats

### Individual Dependency File

Most dependencies use this format:

```yaml
# metadata/pytorch.yml

name: pytorch                      # Required: canonical name
description: PyTorch machine learning framework  # Required: min 10 chars
source: container                  # Optional: how obtained (container, submodule, fetched)

basename_matches:                  # Exact basename matches
  - libtorch.so
  - libc10.so

directory_matches:                 # Directory path patterns
  - ATen
  - c10
  - torch
```

### List Format (cuda.yml)

For related packages, a list format can be used:

```yaml
# metadata/cuda.yml

dependencies:
- name: cuda
  description: CUDA Runtime API libraries, headers, and device code linking
  source: container
  basename_matches:
    - libcudart_static.a
  directory_matches:
    - cuda-*
    - cuda
    - cooperative_groups
    - cub
    - thrust
```

## Field Names Reference

**Current field names** (as of latest schema):
- `basename_matches` - Exact filename matches
- `directory_matches` - Path component patterns

## Iterative Pattern Development

This section describes the recommended workflow for achieving high coverage through iterative pattern refinement.

### Workflow Steps

1. **Run the scanner** on your build directory:
   ```bash
   python scan_build_artifacts.py --build-dir /path/to/build
   ```

2. **Examine scan_output/unknown.yml** to identify unmapped artifacts:
   ```bash
   cat scan_output/unknown.yml
   ```

   Example output:
   ```yaml
   summary:
     count: 42
     action_required: Add patterns to YAML files in metadata/ for these artifacts

   artifacts:
     - /build/3rdparty/newlib/include/foo.h
     - /usr/local/cuda-13.0/include/cuda.h
     - libfoo.so
     - -lbar
   ```

3. **Analyze patterns** in unknown artifacts:
   - Group artifacts by logical dependency
   - Identify common directory paths
   - Note exact library names and linker flags
   - Look for version patterns (e.g., cuda-12.9, cuda-13.0)

4. **Add or update patterns** in metadata YAML files:
   - For new dependencies: Copy `_template.yml` and create new file
   - For existing dependencies: Update relevant YAML file
   - Use the most powerful matching strategy (see below)

5. **Validate your changes**:
   ```bash
   python scan_build_artifacts.py --validate
   ```

6. **Re-run scanner** to verify improvements:
   ```bash
   python scan_build_artifacts.py
   ```

7. **Check results**:
   ```bash
   # Check summary in scan_output/known.yml
   grep "coverage:" scan_output/known.yml

   # Check remaining unknowns
   grep "count:" scan_output/unknown.yml
   ```

8. **Repeat** steps 2-7 until `scan_output/unknown.yml` shows `count: 0`

### Achieving 100% Coverage

The goal is to reduce unknown artifacts to zero. Key strategies:

- **Start with directory_matches**: Most powerful pattern type (see below)
- **Use version-agnostic patterns**: Match across multiple versions (see next section)
- **Group related artifacts**: Single dependency file can match headers, libs, and linker flags
- **Test incrementally**: Add patterns for one dependency at a time
- **Validate frequently**: Catch syntax errors early with `--validate`

## Version-Agnostic Pattern Matching

For dependencies with multiple versions (e.g., CUDA 12.9, 13.0), use patterns that match all versions.

### Problem

Artifacts from different CUDA versions:
```
/usr/local/cuda-12.9/include/cuda.h
/usr/local/cuda-13.0/include/cuda.h
/usr/local/cuda/include/cuda.h
```

### Solution: Version-Agnostic Patterns

Use `directory_matches` with version-agnostic patterns:

```yaml
# metadata/cuda.yml
name: cuda-cudart
description: CUDA Runtime Library

directory_matches:
  - cuda-12.9      # Matches /cuda-12.9/ paths
  - cuda-13.0      # Matches /cuda-13.0/ paths
  - cuda           # Matches /cuda/ paths (generic fallback)
```

### When to Use This Approach

- **Multiple versions installed**: Different CUDA/TensorRT versions in same environment
- **Version symlinks**: Generic paths like `/usr/local/cuda/` alongside versioned ones
- **Forward compatibility**: Pattern works for future versions without updates
- **Container evolution**: Handles version changes between container builds

### Best Practices

1. **List specific versions first**: More specific patterns take priority
   ```yaml
   directory_matches:
     - cuda-12.9    # Specific version
     - cuda-13.0    # Specific version
     - cuda         # Generic fallback
   ```

2. **Use with basename_matches**: Combine with exact filename matching
   ```yaml
   basename_matches:
     - libcudart.so.12
     - libcudart.so.13

   directory_matches:
     - cuda-12.9
     - cuda-13.0
     - cuda
   ```

3. **Test across versions**: Verify patterns work with different installations

4. **Document version ranges**: Add comments for clarity
   ```yaml
   directory_matches:
     - cuda-12.9    # CUDA 12.9.x
     - cuda-13.0    # CUDA 13.0.x
     - cuda         # Generic (all versions)
   ```

## Adding Patterns

### When You See Unknown Artifacts

After running the scanner, check `scan_output/unknown.yml`:

```yaml
summary:
  count: 2
  action_required: Add patterns to YAML files in metadata/ for these artifacts

artifacts:
  - /build/3rdparty/newlib/include/foo.h
  - libfoo.so
```

### Option A: Add to Existing Dependency

If `libfoo.so` belongs to an existing dependency (e.g., `pytorch`):

1. Open `metadata/pytorch.yml`
2. Add to the `basename_matches` list:
   ```yaml
   basename_matches:
     - libtorch.so
     - libfoo.so      # ← Add here
   ```
3. Re-run scanner:
   ```bash
   python ../scan_build_artifacts.py
   ```

### Option B: Create New Dependency

If this is a new dependency:

1. Copy the template:
   ```bash
   cd metadata/
   cp _template.yml foo-library.yml
   ```

2. Edit the file:
   ```yaml
   name: foo-library
   description: Foo library for data processing
   source: submodule

   basename_matches:
     - libfoo.so
     - libfoo.a

   directory_matches:
     - foo-library
   ```

3. Validate and re-run:
   ```bash
   python ../scan_build_artifacts.py --validate
   python ../scan_build_artifacts.py
   ```

## Pattern Matching Behavior

The scanner uses a **2-tier matching strategy**:

### 1. Exact Basename Matching (HIGH confidence)
Matches exact filenames:

```yaml
basename_matches:
  - libcudart.so.12      # Matches only "libcudart.so.12" exactly
  - libcudart.so.12.0    # Matches only "libcudart.so.12.0" exactly
```

### 2. Path Alias Matching (MEDIUM confidence)
Matches directory components in paths. **Now supports multi-directory patterns!**

**Single component:**
```yaml
directory_matches:
  - pytorch      # Matches any path containing /pytorch/
                 # Example: /build/pytorch/include/torch.h ✓
```

**Multi-directory (NEW):**
```yaml
directory_matches:
  - 3rdparty/cutlass           # Matches /3rdparty/cutlass/ sequence
  - external/NVIDIA/cutlass    # Matches full /external/NVIDIA/cutlass/ sequence
```

**Matching rules:**
- Exact component match only (no substring matching)
- `"foo/bar"` matches `/home/foo/bar/file.h` ✓
- `"foo/bar"` does NOT match `/home/foobar/file.h` ✗
- `"oo/ba"` does NOT match `/foo/bar/file.h` ✗
- Rightmost match wins if pattern appears multiple times in path

**Priority of the matches** (more than one entry can match a file):
1. A `basename_matches` pattern that is equal to the file name.
2. The `directory_matches` pattern that ends deepest in the path.
3. If two patterns end at the same directory, the pattern with more components.

A vendor directory has one of the names in `VENDOR_MARKERS` of `_pattern_matcher.py`, for example `ext`,
`third_party`, `external`, `vendor` or `deps`. A vendor directory below the best directory match has priority over
rule 2 and rule 3. A file below `<vendor directory>/<name>/` then gets the name `<name>`. Its version is the result
of `git describe` in a Git submodule below `_deps/`. In each other location, the file gets no version. The scan
does not use a `<name>` that it does not know. The build step looks for the content of each such file in the
attribution database. With no file mapping for that content, the build step tries to add one for the name and the
version of the scan. With no name or no version, it reports the file as a file with no attribution data.

### Pattern Matching Power Ranking

**Most Powerful → Least Powerful:**

1. **directory_matches** - Matches entire directories of headers/files
   - Example: `directory_matches: [pytorch]` matches 4,822+ PyTorch headers
   - Single pattern can cover hundreds or thousands of artifacts

2. **basename_matches** - Matches specific library files
   - Example: `basename_matches: [libtorch.so]` matches one library
   - Good for targeting specific libraries

**Recommendation:** Start with `directory_matches` for maximum coverage with minimal patterns.

## Required Fields

Every dependency MUST have:

```yaml
name: my-dep        # Required: lowercase, hyphenated, + allowed
description: "..."  # Required: minimum 10 characters
```

At least one pattern section is required:
- `basename_matches` (exact filenames)
- `directory_matches` (path components)

## Optional Fields

```yaml
version: "1.0"                           # Optional: version string
source: "container"                      # Optional: how obtained
```

Valid `source` values:
- `submodule` - Git submodules in 3rdparty/ directory
- `container` - Pre-installed in container image (e.g., PyTorch, CUDA)
- `fetched` - Downloaded from URL and built from source

### Version of an entry

A file can get the name of the entry from a `basename_matches` pattern or from a `directory_matches` pattern.
For such a file, the scan reports `version`, if no other source gives a version.
The other sources are the tag in `3rdparty/fetch_content.json`, `git describe` in a Git submodule below `_deps/`,
and the version files and paths of some packages. `_get_special_version` in `_pattern_matcher.py` lists these
packages.
The tag is the tag of the name, or the tag of the fetched dependency whose `_deps/` directory holds the file.
The key applies to each such file of the name, not only to the files that the entry matches.
Thus two entries of one name must not have different versions. The scan prints a warning for a second version.
For a second copy at a different commit, use an entry with a different name.
The key does not apply to a file that gets the name in a different way. Examples are a package resolver (dpkg,
rpm, Python), a vendor directory and a library file name (`lib<name>.so`).

The scan makes one list of the versions that it reports for each name. A name with no reported version has no
list. The build input files can map to more than one record of a name. The attribution step then keeps only the
records with a version of the list of that name. It keeps each record of a name that has no list.
Thus do not use the key in an entry with the name of a package or of a fetched dependency.
Use the key for a copy of code from a project that the build does not fetch.
The attribution database uses the version in the record key `<name>/<version>`, so a version must not contain `/`.
Use the commit SHA or the release number.

## Multi-Directory Pattern Examples

### Example 1: Single vs Multi-Directory Patterns

```yaml
# Example: CUDA patterns
name: cuda
description: CUDA Runtime API libraries
source: container

directory_matches:
  - cuda              # Single: matches any /cuda/ in path
  - cuda-*            # Glob: matches /cuda-12/, /cuda-13/, etc.
  - cooperative_groups  # Specific CUDA component
```

**Why multi-directory?** Prevents false positives:
- `"cuda"` alone might match unrelated paths
- Specific component names like `cooperative_groups` are safer

### Example 2: Container-Installed Framework

```yaml
# Example: PyTorch patterns
name: pytorch
description: PyTorch machine learning framework
source: container

directory_matches:
  - ATen              # PyTorch tensor library
  - c10               # Core library
  - torch             # Main framework
```

These patterns match container-installed PyTorch at paths like `/usr/local/lib/python/torch/`

**Note:** Most vendored/fetched dependencies are handled automatically by `fetch_content.json` and vendor inference. YAML patterns are only needed for container-installed packages. One exception is code from a different project in a first-party directory, which also needs a YAML pattern. The section "Structure" gives the other cases.

## Finding Which File to Edit

Search by library name:

```bash
cd metadata/
grep -r "libtorch.so" .
# Output: ./pytorch.yml:  - libtorch.so
```

Search by dependency name:

```bash
grep -E "^(- )?name: pytorch" *.yml
# Output: pytorch.yml:name: pytorch
```

List all dependencies:

```bash
grep -E "^(- )?name:" *.yml | sort
```

Search in list format files (cuda.yml):

```bash
grep -A 5 "name: cuda" cuda.yml
```

## Validation

### Manual Validation

After adding patterns, validate the YAML structure:

```bash
python ../scan_build_artifacts.py --validate
```

Expected output:

```
================================================================================
YAML Validation
================================================================================

✓ cuda.yml:cuda
✓ pytorch.yml
✓ tensorrt.yml
✓ cpython.yml
✓ nvshmem.yml
✓ nixl.yml

================================================================================
Results: 6/6 valid, 0/6 invalid
================================================================================
```

### Re-run Scanner

After adding patterns, re-run the scanner:

```bash
python ../scan_build_artifacts.py
```

Check `scan_output/unknown.yml` - should have fewer (or zero) artifacts:

```yaml
summary:
  count: 0  # Improved from previous run!
  coverage: 100.0%

artifacts: []
```

### Schema Validation

The `_schema.yml` file defines validation rules:
- Required fields: `name`, `description`
- Field types (string, array, etc.)
- Field patterns (e.g., linker flags must start with `-l`)
- Minimum lengths
- Unique items in arrays

## Code from a different project in a first-party directory

`tensorrt-llm.yml` gives the name `tensorrt-llm` to the Modeling V2 source directories. The scan ignores the
files with this name, so they get no attribution. A header in these directories that comes from a different
project must have an entry with the name of that project:

1. Find the pattern file of the project. If there is none, make a new pattern file.
2. Add the directory or the file name of the header to the entry. "Priority of the matches" gives the entry that
   the scan uses.
3. Add a `version` key to the entry. Use the commit SHA or the release number of the code, with no `/`. The scan
   reports this version, and the attribution database uses it as the record version.
4. Add the record and the file mappings with `trtllm-sbom import` and `trtllm-sbom map-files` (see
   `scripts/attribution/README.md`). After a later change to the header, the build step adds the new file mapping
   to this record automatically.
5. Add the path of the header and the name of the entry to `_MARKED_HEADERS` or to `_UNMARKED_HEADERS` in
   `tests/unittest/_torch/modeling_v2/test_modeling_v2_native_attribution.py`. Use `_MARKED_HEADERS` if the header
   has a mark (see "Limits of the check"). If not, use `_UNMARKED_HEADERS`.

Some projects already have a name in the scan. An example is `flashinfer`, a package in the build image. The scan
reports no version for the files of that package. With an entry of the name `flashinfer`, the version of the entry
would be the only version in the list of that name. The attribution step would then remove the record of a later
package version (see "Version of an entry"). For such a project, use a different name for the entry (for example
`flashinfer-quantization`).

### Limits of the check

The build step does not examine the files with the name `tensorrt-llm`. It prints no message for a header in
these directories that has code of a different project and no entry. The wheel then has no notice of that project.

The test file of step 5 is the only check. It examines each header in the directories of `tensorrt-llm.yml`.
The test fails for a header in one of these conditions:

- The scan gives the header a name that is not its expected name. For a header in the two lists, the expected
  name is the name in the list. For each other header, it is `tensorrt-llm`.
- The header has a mark, and the scan gives it the name `tensorrt-llm`.
- The attribution database has a record for the content of the header, and the scan gives the header a different
  name. This condition finds a copy with no change of a file that has a record.

A header of TensorRT-LLM can have a line that the second condition or the third condition reports. For such a
header, add an entry to `_REVIEWED_HEADERS` of the test file, with the reason and the reported lines. For the
third condition, the reported line is `record of <name>`. The two conditions then ignore these lines. They report
each other line of the header, and the first condition stays.

A mark is one of these lines:

- A copyright line or an `SPDX-FileCopyrightText` line that names a holder other than NVIDIA. The word is
  `Copyright` or `COPYRIGHT`. The word `copyright` starts a notice only before `(c)`, `(C)`, `©` or a year.
  `_SENTENCE_WORDS` of the test file has the first words of a sentence, such as "notice". With no year and no
  copyright sign before such a word, the line is not a notice.
- An `SPDX-License-Identifier` line with an identifier that is not in `_NVIDIA_LICENSE_IDS` of the test file.
  `Apache-2.0` is in that list.
- A line with the words "vendored from" and a source that is not TensorRT-LLM.
- A line with an origin phrase and a URL. The URL starts with `http://` or `https://` and can also be on the next
  line. A URL of this repository or of the Apache license text is not a mark. The origin phrases are "adapted
  from", "adopted from", "copied from", "ported from", "derived from", "taken from", "forked from", "modified
  from", "borrowed from", "vendored from", "copy of", "port of", "fork of", "based on" and "inspired by". One
  word can be between the two words of a phrase with "from".
- A line with an origin phrase and the name of a project. The test knows only the names in `_PROJECT_NAMES` of
  the test file. The phrases "based on" and "inspired by" are not sufficient for this mark.
- A line with an origin phrase and the repository of a dependency in `3rdparty/fetch_content.json`. The phrases
  "based on" and "inspired by" are not sufficient for this mark.

The test does not find these headers:

- A header with code of a different project and no mark, if the database has no record for its content. A copy
  with no change of a file that has no record is such a header.
- A header that gives its source in a different form. One example is a project name or a URL on a line with no
  origin phrase. Other examples are a license text with no `SPDX-License-Identifier` line, and a holder name on
  the line after the copyright line.
- A header that names, with an origin phrase, only a project that `_PROJECT_NAMES` does not have.
- A header of a different project with the identifier `Apache-2.0` and no other mark.
- A header of the two lists that also has code of a second project. The mark check examines only the headers
  that the scan ignores.
- A header in `cpp/` or in `tensorrt_llm/executor/native/`. The scan code gives the name `tensorrt-llm` to these
  directories (`_add_project_root_pattern` in `_pattern_matcher.py`), and no test examines them.

The scan reads only headers and libraries. Thus no step examines the source files (`.cu`, `.cpp`) of these
directories.

Thus the review of a new native header must find the source of its code.

## Common Mistakes

### 1. Using Old Field Names

```yaml
patterns: [...]           # ❌ Wrong (old name)
basename_matches: [...]   # ✓ Correct

path_components: [...]    # ❌ Wrong (old name)
directory_matches: [...]  # ✓ Correct
```

### 2. Missing Required Fields

```yaml
name: my-dep        # ✓ Required
description: "..."  # ✓ Required (min 10 chars)
```

### 3. Empty Pattern Sections

```yaml
basename_matches: []        # ❌ Need at least one pattern section
directory_matches: []
```

Must have at least one of: `basename_matches` or `directory_matches`.

### 5. Substring Matching in directory_matches

```yaml
directory_matches:
  - oo/ba           # ❌ Won't match /foo/bar/ (no substring matching)
  - foo/bar         # ✓ Correct (exact component match)
```

### 6. Invalid source Field

```yaml
source: apt           # ❌ Wrong (old enum value)
source: container     # ✓ Correct (new enum)
source: pip           # ❌ Wrong (old enum value)
source: submodule     # ✓ Correct (new enum)
```

### 7. Duplicate Patterns Across Files

Scanner will warn if same pattern appears in multiple files:

```
Warning: Duplicate pattern 'libfoo.so' found in bar.yml
(previously mapped to 'foo', now 'bar')
```

Last loaded file wins (alphabetical order). Remove duplicates.

### 8. Invalid Name Format

```yaml
name: MyDep         # ❌ Wrong (uppercase)
name: my_dep        # ❌ Wrong (underscore)
name: my-dep        # ✓ Correct (lowercase, hyphenated)
name: cuda-12       # ✓ Correct (numbers ok)
name: libstdc++6    # ✓ Correct (+ allowed)
```

## Troubleshooting

### Issue: Unknown artifacts not resolving after adding pattern

**Cause**: Pattern doesn't match artifact path.

**Solution**:
1. Check exact artifact path in `scan_output/unknown.yml`
2. Use correct field names: `basename_matches`, not `patterns`
3. For directories, use `directory_matches`
4. Check for typos in pattern

Example:
```yaml
# If unknown.yml shows:
artifacts:
  - /build/pytorch/lib/libtorch.so.2.0

# Add exact match:
basename_matches:
  - libtorch.so.2.0

# OR use directory matching:
directory_matches:
  - pytorch
```

### Issue: Multi-directory pattern not working

**Cause**: Substring matching expectations.

**Solution**:
- Multi-directory patterns require **exact component matches**
- `"oo/ba"` will NOT match `/foo/bar/`
- Use full component names: `"foo/bar"`

Example:
```yaml
directory_matches:
  - vendor/cutlass      # ✓ Matches /vendor/cutlass/
  - cutlass             # ✓ Also works (single component)
  - end/cutlass         # ❌ Won't match /vendor/cutlass/ (no substring matching)
```

### Issue: Validation fails with schema error

**Cause**: YAML structure doesn't match schema.

**Solution**:
1. Compare with `_template.yml`
2. Ensure required fields present (`name`, `description`)
3. Use correct field names: `basename_matches`, `directory_matches`

Example error:
```
❌ foo.yml: 'description' is too short (minimum 10 characters)
```

Fix:
```yaml
description: "Foo library for data processing"  # At least 10 chars
```

### Issue: Coverage decreased after changes

**Cause**: Removed or moved patterns incorrectly.

**Solution**:
1. Check git diff to see what changed
2. Re-add removed patterns
3. Run validation to ensure no syntax errors

```bash
git diff metadata/
python ../scan_build_artifacts.py --validate
```

## Best Practices

1. **Only add YAML patterns when necessary** - Most deps are handled by dpkg, fetch_content, or vendor inference
2. **Use `source: container`** for container-installed packages (PyTorch, CUDA, TensorRT)
3. **Use descriptive names**: `cuda` not `cudart`
4. **Start with directory_matches**: Most powerful pattern type for coverage
5. **Use version-agnostic patterns**: Match multiple versions with single pattern (e.g., `cuda-*`)
6. **Validate after changes**: `python ../scan_build_artifacts.py --validate`
7. **Test coverage**: Re-run scanner after adding patterns
8. **Use correct field names**: `basename_matches`, `directory_matches`

## Resolution Strategy

The scanner uses a **two-tier resolution strategy**:

### PRIMARY: dpkg-query
- System-installed packages
- High confidence
- Handles all CUDA, system libraries automatically

### FALLBACK: Pattern Matching
Only used when dpkg-query doesn't know about the artifact:
1. **fetch_content.json** → Automatic `_deps/<name>-src` aliases
2. **Vendor inference** → Paths with `third-party/`, `_deps/`, `3rdparty/`, etc.
3. **YAML patterns** → Container-installed packages
4. **Generic library inference** → Low confidence fallback

**Key insight**: Most dependencies are resolved automatically. YAML patterns are only needed for container-installed packages that aren't dpkg-managed (PyTorch, CUDA, TensorRT, etc.). One exception is code from a different project in a first-party directory, which also needs a YAML pattern. The section "Structure" gives the other cases.

## Example: Complete Dependency File

```yaml
# metadata/pytorch.yml

name: pytorch
description: PyTorch machine learning framework
source: container

basename_matches:
  - libc10.so
  - libc10_cuda.so
  - libtorch.so
  - libtorch_python.so

directory_matches:
  - ATen
  - c10
  - caffe2
  - torch
```

## Schema Reference

See `_schema.yml` for full JSON schema definition.

Key constraints:
- `name`: Required, string, pattern `^[a-z0-9-+]+$`, min length 1
- `description`: Required, string, min length 10
- `version`: Optional, string, min length 1, no `/`. See "Version of an entry".
- `basename_matches`: Optional, array of strings, unique items
- `directory_matches`: Optional, array of strings, unique items (supports multi-directory)
- `source`: Optional, enum (submodule/container/fetched)

At least one of `basename_matches` or `directory_matches` required.

## Support

For issues or questions:
- Review `_schema.yml` for validation rules
- See `_template.yml` for new dependency template
- Run `python ../scan_build_artifacts.py --help` for CLI options
- Check scanner source code: `scan_build_artifacts.py` (PatternMatcher class, lines 620-926)
- Review output files: `scan_output/known.yml` and `scan_output/unknown.yml`
- See main README: `../README.md` for architecture and workflow details
