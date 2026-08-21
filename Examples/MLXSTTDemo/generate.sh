#!/bin/bash
# Regenerate the Xcode project and work around an XcodeGen quirk: it adds the
# local package to the navigator as a *folder reference*, and recent Xcode
# versions auto-detect that folder as a package too, producing
#   "The workspace contains multiple references with the same GUID
#    'PACKAGE:...::MAINGROUP'"
# The fix strips the folder reference; the real XCLocalSwiftPackageReference
# stays untouched.
set -e
cd "$(dirname "$0")"
xcodegen generate

# Seed Package.resolved from the root package so dependency resolution can
# use the local SPM cache without hitting the network
# (xcodebuild -onlyUsePackageVersionsFromResolvedFile).
SWIFTPM_DIR="MLXSTTDemo.xcodeproj/project.xcworkspace/xcshareddata/swiftpm"
mkdir -p "$SWIFTPM_DIR"
git -C ../.. show HEAD:Package.resolved > "$SWIFTPM_DIR/Package.resolved"
echo "seeded Package.resolved"

python3 - <<'EOF'
import re

p = "MLXSTTDemo.xcodeproj/project.pbxproj"
s = open(p).read()

m = re.search(
    r'\t\t([A-F0-9]{24}) /\* mlx-audio-swift \*/ = '
    r'\{isa = PBXFileReference; lastKnownFileType = folder;[^\n]*\n', s)
if not m:
    print("no folder reference found, nothing to strip")
    raise SystemExit

fid = m.group(1)
s = s.replace(m.group(0), "")
# remove the folder ref from the Packages group children
s = re.sub(r'\t\t\t\t' + fid + r' /\* mlx-audio-swift \*/,\n', "", s)
# remove the now-empty Packages group block
s = re.sub(
    r'\t\t[A-F0-9]{24} /\* Packages \*/ = \{\n'
    r'\t\t\tisa = PBXGroup;\n'
    r'\t\t\tchildren = \(\n'
    r'\t\t\t\);\n'
    r'\t\t\tname = Packages;\n'
    r'\t\t\tsourceTree = "<group>";\n'
    r'\t\t\};\n', "", s)
# remove the Packages group from its parent group's children
s = re.sub(r'\t\t\t\t[A-F0-9]{24} /\* Packages \*/,\n', "", s)

open(p, "w").write(s)
print("stripped duplicate package folder reference")
EOF
