#!/usr/bin/env python3
"""Generate ios/SOLBE.xcodeproj for SOLBE iOS without external tools."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

IOS_DIR = Path(__file__).resolve().parent.parent
APP_DIR = IOS_DIR / "SOLBEApp"
LOCAL_PACKAGES: list[tuple[str, str]] = [
    ("Packages/SpektrafilmCore", "SpektrafilmCore"),
    ("../OpticalBokehKit", "OpticalBokehKit"),
]
OPAQUE_RESOURCE_FOLDERS = {"LensPacks", "CoreMLModels"}
XCODEPROJ_DIR = IOS_DIR / "SOLBE.xcodeproj"
PBXPROJ_PATH = XCODEPROJ_DIR / "project.pbxproj"
SCHEME_DIR = XCODEPROJ_DIR / "xcshareddata" / "xcschemes"
SCHEME_PATH = SCHEME_DIR / "SOLBE.xcscheme"
# Requests com.apple.developer.kernel.increased-memory-limit for full-resolution 48MP exports.
ENTITLEMENTS_REL_PATH = "SOLBEApp/SOLBE.entitlements"


def make_id(key: str) -> str:
    """Return a deterministic 24-character uppercase hex Xcode object ID."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24].upper()


def pbx_quote(value: str) -> str:
    """Quote a string for pbxproj if it contains non-alphanumeric characters."""
    safe_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._/")
    if value and all(c in safe_chars for c in value):
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def collect_app_files() -> tuple[list[Path], Path | None, list[Path], list[Path], Path | None]:
    """Scan SOLBEApp for Swift sources, Assets.xcassets, folder resources, xcstrings, and Info.plist."""
    if not APP_DIR.exists():
        raise FileNotFoundError(f"Missing SOLBEApp directory at {APP_DIR}")

    swift_files: list[Path] = []
    assets_dir: Path | None = None
    resource_folders: list[Path] = []
    xcstrings_files: list[Path] = []
    info_plist: Path | None = None

    for root, dirs, files in os.walk(APP_DIR):
        root_path = Path(root)
        # Do not descend into .xcassets or opaque resource bundles/folders
        if "Assets.xcassets" in dirs:
            assets_dir = root_path / "Assets.xcassets"
            dirs.remove("Assets.xcassets")
        for folder_name in sorted(OPAQUE_RESOURCE_FOLDERS):
            if folder_name in dirs:
                resource_folders.append(root_path / folder_name)
                dirs.remove(folder_name)
        dirs.sort()
        for fname in sorted(files):
            fpath = root_path / fname
            if fname.endswith(".swift"):
                swift_files.append(fpath)
            elif fname.endswith(".xcstrings"):
                # Localizable.xcstrings, InfoPlist.xcstrings, ...
                xcstrings_files.append(fpath)
            elif fname == "Info.plist":
                info_plist = fpath

    return swift_files, assets_dir, resource_folders, xcstrings_files, info_plist


def build_group_tree(
    rel_paths: list[tuple[Path, str, str]],
) -> tuple[dict[tuple[str, ...], dict], dict[Path, str]]:
    """
    Build a hierarchical PBXGroup structure for files relative to IOS_DIR.
    Returns (groups_by_tuple_path, file_ref_ids_by_path).
    """
    groups: dict[tuple[str, ...], dict] = {
        (): {
            "id": make_id("group:root"),
            "name": None,
            "path": None,
            "children_groups": [],
            "children_files": [],
        }
    }
    file_refs: dict[Path, str] = {}

    def ensure_group(parts: tuple[str, ...]) -> dict:
        if parts in groups:
            return groups[parts]
        parent = ensure_group(parts[:-1])
        gid = make_id(f"group:{'/'.join(parts)}")
        grp = {
            "id": gid,
            "name": parts[-1],
            "path": parts[-1],
            "children_groups": [],
            "children_files": [],
        }
        groups[parts] = grp
        parent["children_groups"].append((parts[-1], gid))
        return grp

    for abs_path, file_type, role in rel_paths:
        rel = abs_path.relative_to(IOS_DIR)
        parts = rel.parts
        parent_parts = parts[:-1]
        parent_grp = ensure_group(parent_parts)
        fref_id = make_id(f"fileref:{rel.as_posix()}")
        file_refs[abs_path] = fref_id
        parent_grp["children_files"].append((parts[-1], fref_id, file_type, role))

    return groups, file_refs


def generate_pbxproj() -> str:
    swift_files, assets_dir, resource_folders, xcstrings_files, info_plist = collect_app_files()
    if not swift_files:
        raise RuntimeError(f"No .swift files found under {APP_DIR}")

    # Track all file references under SOLBEApp
    all_files: list[tuple[Path, str, str]] = []
    for sf in swift_files:
        all_files.append((sf, "sourcecode.swift", "source"))
    if assets_dir is not None:
        all_files.append((assets_dir, "folder.assetcatalog", "resource"))
    for res_folder in resource_folders:
        all_files.append((res_folder, "folder", "resource"))
    for xcstrings_file in xcstrings_files:
        all_files.append((xcstrings_file, "text.json.xcstrings", "resource"))
    if info_plist is not None:
        all_files.append((info_plist, "text.plist.xml", "plist"))

    # The public checkout keeps all notices at its root.
    root = IOS_DIR / ".."
    notices = IOS_DIR / "Public" if (IOS_DIR / "Public").is_dir() else root
    upstream = root / "spektrafilm-0.3.3" if notices != root else root
    for document in (notices / "THIRD_PARTY_NOTICES.md", notices / "APACHE-2.0.txt",
                     upstream / "LICENSE", upstream / "SPEKTRAFILM_LICENSE.txt"):
        if not document.is_file():
            raise FileNotFoundError(document)
        all_files.append((document, "text", "resource"))

    groups, file_refs = build_group_tree(all_files)

    # Core object IDs
    project_id = make_id("project:SOLBE")
    proj_cfg_list_id = make_id("cfglist:project")
    proj_debug_cfg_id = make_id("cfg:project:Debug")
    proj_release_cfg_id = make_id("cfg:project:Release")

    target_id = make_id("target:SOLBE")
    target_cfg_list_id = make_id("cfglist:target:SOLBE")
    target_debug_cfg_id = make_id("cfg:target:SOLBE:Debug")
    target_release_cfg_id = make_id("cfg:target:SOLBE:Release")

    product_ref_id = make_id("product:SOLBE.app")
    products_group_id = make_id("group:Products")

    sources_phase_id = make_id("phase:sources")
    frameworks_phase_id = make_id("phase:frameworks")
    resources_phase_id = make_id("phase:resources")

    package_entries = [
        (
            rel_path,
            product_name,
            make_id(f"localpkg:{rel_path}"),
            make_id(f"pkgprod:{product_name}"),
            make_id(f"buildfile:pkg:{product_name}"),
        )
        for rel_path, product_name in LOCAL_PACKAGES
    ]

    # Add Products group to root group
    groups[()]["children_groups"].append(("Products", products_group_id))

    # Build file entries for sources & resources
    build_files: list[tuple[str, str, str, str]] = []  # (bf_id, label, ref_key, ref_id)
    source_build_ids: list[tuple[str, str]] = []
    resource_build_ids: list[tuple[str, str]] = []

    for abs_path, _, role in all_files:
        fref_id = file_refs[abs_path]
        name = abs_path.name
        if role == "source":
            bf_id = make_id(f"buildfile:src:{abs_path.relative_to(IOS_DIR).as_posix()}")
            build_files.append((bf_id, f"{name} in Sources", "fileRef", fref_id))
            source_build_ids.append((bf_id, f"{name} in Sources"))
        elif role == "resource":
            bf_id = make_id(f"buildfile:res:{abs_path.relative_to(IOS_DIR).as_posix()}")
            build_files.append((bf_id, f"{name} in Resources", "fileRef", fref_id))
            resource_build_ids.append((bf_id, f"{name} in Resources"))

    for _, product_name, _, prod_dep_id, bf_id in package_entries:
        build_files.append(
            (bf_id, f"{product_name} in Frameworks", "productRef", prod_dep_id)
        )

    info_plist_rel = (
        info_plist.relative_to(IOS_DIR).as_posix()
        if info_plist is not None
        else "SOLBEApp/Info.plist"
    )

    lines: list[str] = [
        "// !$*UTF8*$!",
        "{",
        "\tarchiveVersion = 1;",
        "\tclasses = {",
        "\t};",
        "\tobjectVersion = 56;",
        "\tobjects = {",
        "",
        "/* Begin PBXBuildFile section */",
    ]

    for bf_id, label, ref_key, ref_id in build_files:
        lines.append(
            f"\t\t{bf_id} /* {label} */ = {{isa = PBXBuildFile; {ref_key} = {ref_id} /* {label.split(' in ')[0]} */; }};"
        )
    lines.extend(["/* End PBXBuildFile section */", ""])

    # PBXFileReference section
    lines.append("/* Begin PBXFileReference section */")
    lines.append(
        f"\t\t{product_ref_id} /* SOLBE.app */ = {{isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = SOLBE.app; sourceTree = BUILT_PRODUCTS_DIR; }};"
    )
    for abs_path, file_type, _ in all_files:
        fref_id = file_refs[abs_path]
        name = abs_path.name
        lines.append(
            f"\t\t{fref_id} /* {name} */ = {{isa = PBXFileReference; lastKnownFileType = {file_type}; path = {pbx_quote(name)}; sourceTree = \"<group>\"; }};"
        )
    lines.extend(["/* End PBXFileReference section */", ""])

    # PBXFrameworksBuildPhase section
    lines.extend(
        [
            "/* Begin PBXFrameworksBuildPhase section */",
            f"\t\t{frameworks_phase_id} /* Frameworks */ = {{",
            "\t\t\tisa = PBXFrameworksBuildPhase;",
            "\t\t\tbuildActionMask = 2147483647;",
            "\t\t\tfiles = (",
        ]
    )
    for _, product_name, _, _, bf_id in package_entries:
        lines.append(f"\t\t\t\t{bf_id} /* {product_name} in Frameworks */,")
    lines.extend(
        [
            "\t\t\t);",
            "\t\t\trunOnlyForDeploymentPostprocessing = 0;",
            "\t\t};",
            "/* End PBXFrameworksBuildPhase section */",
            "",
        ]
    )

    # PBXGroup section
    lines.append("/* Begin PBXGroup section */")
    for parts in sorted(groups.keys(), key=lambda p: (len(p), p)):
        grp = groups[parts]
        gid = grp["id"]
        label = grp["name"] or "Root"
        lines.append(f"\t\t{gid} /* {label} */ = {{")
        lines.append("\t\t\tisa = PBXGroup;")
        lines.append("\t\t\tchildren = (")
        # Folders first (except Products last), then files
        subgroups = sorted(grp["children_groups"], key=lambda x: (x[0] == "Products", x[0]))
        for cname, cid in subgroups:
            lines.append(f"\t\t\t\t{cid} /* {cname} */,")
        for fname, fid, _, _ in sorted(grp["children_files"], key=lambda x: x[0]):
            lines.append(f"\t\t\t\t{fid} /* {fname} */,")
        lines.append("\t\t\t);")
        if grp["path"] is not None:
            lines.append(f"\t\t\tpath = {pbx_quote(grp['path'])};")
        lines.append('\t\t\tsourceTree = "<group>";')
        lines.append("\t\t};")

    # Products group
    lines.extend(
        [
            f"\t\t{products_group_id} /* Products */ = {{",
            "\t\t\tisa = PBXGroup;",
            "\t\t\tchildren = (",
            f"\t\t\t\t{product_ref_id} /* SOLBE.app */,",
            "\t\t\t);",
            "\t\t\tname = Products;",
            '\t\t\tsourceTree = "<group>";',
            "\t\t};",
            "/* End PBXGroup section */",
            "",
        ]
    )

    # PBXNativeTarget section
    lines.extend(
        [
            "/* Begin PBXNativeTarget section */",
            f"\t\t{target_id} /* SOLBE */ = {{",
            "\t\t\tisa = PBXNativeTarget;",
            f"\t\t\tbuildConfigurationList = {target_cfg_list_id} /* Build configuration list for PBXNativeTarget \"SOLBE\" */;",
            "\t\t\tbuildPhases = (",
            f"\t\t\t\t{sources_phase_id} /* Sources */,",
            f"\t\t\t\t{frameworks_phase_id} /* Frameworks */,",
            f"\t\t\t\t{resources_phase_id} /* Resources */,",
            "\t\t\t);",
            "\t\t\tbuildRules = (",
            "\t\t\t);",
            "\t\t\tdependencies = (",
            "\t\t\t);",
            "\t\t\tname = SOLBE;",
            "\t\t\tpackageProductDependencies = (",
            *[
                f"\t\t\t\t{prod_dep_id} /* {product_name} */,"
                for _, product_name, _, prod_dep_id, _ in package_entries
            ],
            "\t\t\t);",
            "\t\t\tproductName = SOLBE;",
            f"\t\t\tproductReference = {product_ref_id} /* SOLBE.app */;",
            '\t\t\tproductType = "com.apple.product-type.application";',
            "\t\t};",
            "/* End PBXNativeTarget section */",
            "",
        ]
    )

    # PBXProject section
    lines.extend(
        [
            "/* Begin PBXProject section */",
            f"\t\t{project_id} /* Project object */ = {{",
            "\t\t\tisa = PBXProject;",
            "\t\t\tattributes = {",
            "\t\t\t\tBuildIndependentTargetsInParallel = 1;",
            "\t\t\t\tLastSwiftUpdateCheck = 1600;",
            "\t\t\t\tLastUpgradeCheck = 1600;",
            "\t\t\t\tTargetAttributes = {",
            f"\t\t\t\t\t{target_id} = {{",
            "\t\t\t\t\t\tCreatedOnToolsVersion = 16.0;",
            "\t\t\t\t\t};",
            "\t\t\t\t};",
            "\t\t\t};",
            f"\t\t\tbuildConfigurationList = {proj_cfg_list_id} /* Build configuration list for PBXProject \"SOLBE\" */;",
            '\t\t\tcompatibilityVersion = "Xcode 14.0";',
            "\t\t\tdevelopmentRegion = en;",
            "\t\t\thasScannedForEncodings = 0;",
            "\t\t\tknownRegions = (",
            "\t\t\t\ten,",
            "\t\t\t\tja,",
            '\t\t\t\t"zh-Hans",',
            "\t\t\t\tBase,",
            "\t\t\t);",
            f"\t\t\tmainGroup = {groups[()]['id']};",
            "\t\t\tpackageReferences = (",
            *[
                f"\t\t\t\t{local_ref_id} /* XCLocalSwiftPackageReference \"{rel_path}\" */,"
                for rel_path, _, local_ref_id, _, _ in package_entries
            ],
            "\t\t\t);",
            f"\t\t\tproductRefGroup = {products_group_id} /* Products */;",
            '\t\t\tprojectDirPath = "";',
            '\t\t\tprojectRoot = "";',
            "\t\t\ttargets = (",
            f"\t\t\t\t{target_id} /* SOLBE */,",
            "\t\t\t);",
            "\t\t};",
            "/* End PBXProject section */",
            "",
        ]
    )

    # PBXResourcesBuildPhase section
    lines.extend(
        [
            "/* Begin PBXResourcesBuildPhase section */",
            f"\t\t{resources_phase_id} /* Resources */ = {{",
            "\t\t\tisa = PBXResourcesBuildPhase;",
            "\t\t\tbuildActionMask = 2147483647;",
            "\t\t\tfiles = (",
        ]
    )
    for bf_id, label in resource_build_ids:
        lines.append(f"\t\t\t\t{bf_id} /* {label} */,")
    lines.extend(
        [
            "\t\t\t);",
            "\t\t\trunOnlyForDeploymentPostprocessing = 0;",
            "\t\t};",
            "/* End PBXResourcesBuildPhase section */",
            "",
        ]
    )

    # PBXSourcesBuildPhase section
    lines.extend(
        [
            "/* Begin PBXSourcesBuildPhase section */",
            f"\t\t{sources_phase_id} /* Sources */ = {{",
            "\t\t\tisa = PBXSourcesBuildPhase;",
            "\t\t\tbuildActionMask = 2147483647;",
            "\t\t\tfiles = (",
        ]
    )
    for bf_id, label in source_build_ids:
        lines.append(f"\t\t\t\t{bf_id} /* {label} */,")
    lines.extend(
        [
            "\t\t\t);",
            "\t\t\trunOnlyForDeploymentPostprocessing = 0;",
            "\t\t};",
            "/* End PBXSourcesBuildPhase section */",
            "",
        ]
    )

    # XCBuildConfiguration section
    def render_cfg(cfg_id: str, name: str, settings: dict[str, str | list[str]]) -> list[str]:
        out = [
            f"\t\t{cfg_id} /* {name} */ = {{",
            "\t\t\tisa = XCBuildConfiguration;",
            "\t\t\tbuildSettings = {",
        ]
        for k in sorted(settings.keys()):
            v = settings[k]
            qk = pbx_quote(k)
            if isinstance(v, list):
                out.append(f"\t\t\t\t{qk} = (")
                for item in v:
                    out.append(f"\t\t\t\t\t{pbx_quote(item)},")
                out.append("\t\t\t\t);")
            else:
                out.append(f"\t\t\t\t{qk} = {pbx_quote(v)};")
        out.extend(
            [
                "\t\t\t};",
                f"\t\t\tname = {name};",
                "\t\t};",
            ]
        )
        return out

    common_project_settings = {
        "ALWAYS_SEARCH_USER_PATHS": "NO",
        "CLANG_ENABLE_MODULES": "YES",
        "CLANG_ENABLE_OBJC_ARC": "YES",
        "ENABLE_STRICT_OBJC_MSGSEND": "YES",
        "ENABLE_USER_SCRIPT_SANDBOXING": "NO",
        "IPHONEOS_DEPLOYMENT_TARGET": "26.0",
        "LOCALIZATION_PREFERS_STRING_CATALOGS": "YES",
        "SDKROOT": "iphoneos",
        "SUPPORTED_PLATFORMS": "iphoneos iphonesimulator",
        "SWIFT_VERSION": "5.9",
        "TARGETED_DEVICE_FAMILY": "1,2",
    }

    proj_debug = {
        **common_project_settings,
        "DEBUG_INFORMATION_FORMAT": "dwarf",
        "ENABLE_TESTABILITY": "YES",
        "GCC_OPTIMIZATION_LEVEL": "0",
        "MTL_ENABLE_DEBUG_INFO": "INCLUDE_SOURCE",
        "ONLY_ACTIVE_ARCH": "YES",
        "SWIFT_ACTIVE_COMPILATION_CONDITIONS": "DEBUG $(inherited)",
        "SWIFT_OPTIMIZATION_LEVEL": "-Onone",
    }
    proj_release = {
        **common_project_settings,
        "DEBUG_INFORMATION_FORMAT": "dwarf-with-dsym",
        "ENABLE_NS_ASSERTIONS": "NO",
        "MTL_ENABLE_DEBUG_INFO": "NO",
        "SWIFT_COMPILATION_MODE": "wholemodule",
        "SWIFT_OPTIMIZATION_LEVEL": "-O",
        "VALIDATE_PRODUCT": "YES",
    }

    target_common = {
        "ASSETCATALOG_COMPILER_APPICON_NAME": "AppIcon",
        "ASSETCATALOG_COMPILER_GLOBAL_ACCENT_COLOR_NAME": "AccentColor",
        "CODE_SIGN_ENTITLEMENTS": ENTITLEMENTS_REL_PATH,
        "CODE_SIGN_STYLE": "Automatic",
        "CURRENT_PROJECT_VERSION": "10",
        "GENERATE_INFOPLIST_FILE": "NO",
        "INFOPLIST_FILE": info_plist_rel,
        "IPHONEOS_DEPLOYMENT_TARGET": "26.0",
        "LD_RUNPATH_SEARCH_PATHS": ["$(inherited)", "@executable_path/Frameworks"],
        "MARKETING_VERSION": "1.2.2",
        "PRODUCT_BUNDLE_IDENTIFIER": "io.github.shibten.solbe",
        "PRODUCT_NAME": "$(TARGET_NAME)",
        "SUPPORTED_PLATFORMS": "iphoneos iphonesimulator",
        "SWIFT_EMIT_LOC_STRINGS": "YES",
        "SWIFT_VERSION": "5.9",
        "TARGETED_DEVICE_FAMILY": "1,2",
    }

    lines.append("/* Begin XCBuildConfiguration section */")
    lines.extend(render_cfg(proj_debug_cfg_id, "Debug", proj_debug))
    lines.extend(render_cfg(proj_release_cfg_id, "Release", proj_release))
    lines.extend(render_cfg(target_debug_cfg_id, "Debug", target_common))
    lines.extend(render_cfg(target_release_cfg_id, "Release", target_common))
    lines.extend(["/* End XCBuildConfiguration section */", ""])

    # XCConfigurationList section
    lines.extend(
        [
            "/* Begin XCConfigurationList section */",
            f"\t\t{proj_cfg_list_id} /* Build configuration list for PBXProject \"SOLBE\" */ = {{",
            "\t\t\tisa = XCConfigurationList;",
            "\t\t\tbuildConfigurations = (",
            f"\t\t\t\t{proj_debug_cfg_id} /* Debug */,",
            f"\t\t\t\t{proj_release_cfg_id} /* Release */,",
            "\t\t\t);",
            "\t\t\tdefaultConfigurationIsVisible = 0;",
            "\t\t\tdefaultConfigurationName = Release;",
            "\t\t};",
            f"\t\t{target_cfg_list_id} /* Build configuration list for PBXNativeTarget \"SOLBE\" */ = {{",
            "\t\t\tisa = XCConfigurationList;",
            "\t\t\tbuildConfigurations = (",
            f"\t\t\t\t{target_debug_cfg_id} /* Debug */,",
            f"\t\t\t\t{target_release_cfg_id} /* Release */,",
            "\t\t\t);",
            "\t\t\tdefaultConfigurationIsVisible = 0;",
            "\t\t\tdefaultConfigurationName = Release;",
            "\t\t};",
            "/* End XCConfigurationList section */",
            "",
        ]
    )

    # XCLocalSwiftPackageReference section
    lines.append("/* Begin XCLocalSwiftPackageReference section */")
    for rel_path, _, local_ref_id, _, _ in package_entries:
        lines.extend(
            [
                f"\t\t{local_ref_id} /* XCLocalSwiftPackageReference \"{rel_path}\" */ = {{",
                "\t\t\tisa = XCLocalSwiftPackageReference;",
                f"\t\t\trelativePath = {rel_path};",
                "\t\t};",
            ]
        )
    lines.extend(["/* End XCLocalSwiftPackageReference section */", ""])

    # XCSwiftPackageProductDependency section
    lines.append("/* Begin XCSwiftPackageProductDependency section */")
    for _, product_name, _, prod_dep_id, _ in package_entries:
        lines.extend(
            [
                f"\t\t{prod_dep_id} /* {product_name} */ = {{",
                "\t\t\tisa = XCSwiftPackageProductDependency;",
                f"\t\t\tproductName = {product_name};",
                "\t\t};",
            ]
        )
    lines.extend(["/* End XCSwiftPackageProductDependency section */", ""])

    lines.extend(
        [
            "\t};",
            f"\trootObject = {project_id} /* Project object */;",
            "}",
            "",
        ]
    )
    return "\n".join(lines), target_id


def generate_scheme(target_id: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Scheme
   LastUpgradeVersion = "1600"
   version = "1.7">
   <BuildAction
      parallelizeBuildables = "YES"
      buildImplicitDependencies = "YES"
      buildArchitectures = "Automatic">
      <BuildActionEntries>
         <BuildActionEntry
            buildForTesting = "YES"
            buildForRunning = "YES"
            buildForProfiling = "YES"
            buildForArchiving = "YES"
            buildForAnalyzing = "YES">
            <BuildableReference
               BuildableIdentifier = "primary"
               BlueprintIdentifier = "{target_id}"
               BuildableName = "SOLBE.app"
               BlueprintName = "SOLBE"
               ReferencedContainer = "container:SOLBE.xcodeproj">
            </BuildableReference>
         </BuildActionEntry>
      </BuildActionEntries>
   </BuildAction>
   <TestAction
      buildConfiguration = "Debug"
      selectedDebuggerIdentifier = "Xcode.DebuggerFoundation.Debugger.LLDB"
      selectedLauncherIdentifier = "Xcode.DebuggerFoundation.Launcher.LLDB"
      shouldUseLaunchSchemeArgsEnv = "YES"
      shouldAutocreateTestPlan = "YES">
   </TestAction>
   <LaunchAction
      buildConfiguration = "Debug"
      selectedDebuggerIdentifier = "Xcode.DebuggerFoundation.Debugger.LLDB"
      selectedLauncherIdentifier = "Xcode.DebuggerFoundation.Launcher.LLDB"
      launchStyle = "0"
      useCustomWorkingDirectory = "NO"
      ignoresPersistentStateOnLaunch = "NO"
      debugDocumentVersioning = "YES"
      debugServiceExtension = "internal"
      allowLocationSimulation = "YES">
      <BuildableProductRunnable
         runnableDebuggingMode = "0">
         <BuildableReference
            BuildableIdentifier = "primary"
            BlueprintIdentifier = "{target_id}"
            BuildableName = "SOLBE.app"
            BlueprintName = "SOLBE"
            ReferencedContainer = "container:SOLBE.xcodeproj">
         </BuildableReference>
      </BuildableProductRunnable>
   </LaunchAction>
   <ProfileAction
      buildConfiguration = "Release"
      shouldUseLaunchSchemeArgsEnv = "YES"
      savedToolIdentifier = ""
      useCustomWorkingDirectory = "NO"
      debugDocumentVersioning = "YES">
      <BuildableProductRunnable
         runnableDebuggingMode = "0">
         <BuildableReference
            BuildableIdentifier = "primary"
            BlueprintIdentifier = "{target_id}"
            BuildableName = "SOLBE.app"
            BlueprintName = "SOLBE"
            ReferencedContainer = "container:SOLBE.xcodeproj">
         </BuildableReference>
      </BuildableProductRunnable>
   </ProfileAction>
   <AnalyzeAction
      buildConfiguration = "Debug">
   </AnalyzeAction>
   <ArchiveAction
      buildConfiguration = "Release"
      revealArchiveInOrganizer = "YES">
   </ArchiveAction>
</Scheme>
"""


def main() -> None:
    pbxproj_content, target_id = generate_pbxproj()
    SCHEME_DIR.mkdir(parents=True, exist_ok=True)
    PBXPROJ_PATH.write_text(pbxproj_content, encoding="utf-8", newline="\n")
    SCHEME_PATH.write_text(generate_scheme(target_id), encoding="utf-8", newline="\n")
    print(f"Generated {XCODEPROJ_DIR}")


if __name__ == "__main__":
    main()
