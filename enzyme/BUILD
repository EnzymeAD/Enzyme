load("@bazel_skylib//rules:expand_template.bzl", "expand_template")

# generate compilation commands for enzymemlir - opt
load("@hedron_compile_commands//:refresh_compile_commands.bzl", "refresh_compile_commands")
load("@llvm-project//mlir:tblgen.bzl", "gentbl_cc_library", "td_library")

licenses(["notice"])

package(
    default_applicable_licenses = [],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "enzyme-tblgen-hdrs",
    hdrs = glob(["tools/enzyme-tblgen/*.h"]),
    deps = [
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TableGen",
        "@llvm-project//llvm:config",
    ],
)

cc_binary(
    name = "enzyme-tblgen",
    srcs = glob(["tools/enzyme-tblgen/*.cpp"]),
    visibility = ["//visibility:public"],
    deps = [
        ":enzyme-tblgen-hdrs",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TableGen",
        "@llvm-project//llvm:config",
    ],
)

td_library(
    name = "BlasDerivativesTdFiles",
    srcs = ["Enzyme/BlasDerivatives.td"],
)

gentbl_cc_library(
    name = "call-derivatives",
    strip_include_prefix = "Enzyme",
    tbl_outs = [(
        ["-gen-call-derivatives"],
        "Enzyme/CallDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/InstructionDerivatives.td",
    deps = [":BlasDerivativesTdFiles"],
)

gentbl_cc_library(
    name = "inst-derivatives",
    strip_include_prefix = "Enzyme",
    tbl_outs = [(
        ["-gen-inst-derivatives"],
        "Enzyme/InstructionDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/InstructionDerivatives.td",
    deps = [":BlasDerivativesTdFiles"],
)

gentbl_cc_library(
    name = "intr-derivatives",
    strip_include_prefix = "Enzyme",
    tbl_outs = [(
        ["-gen-intr-derivatives"],
        "Enzyme/IntrinsicDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/InstructionDerivatives.td",
    deps = [":BlasDerivativesTdFiles"],
)

gentbl_cc_library(
    name = "binop-derivatives",
    strip_include_prefix = "Enzyme",
    tbl_outs = [(
        ["-gen-binop-derivatives"],
        "Enzyme/BinopDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/InstructionDerivatives.td",
    deps = [":BlasDerivativesTdFiles"],
)

gentbl_cc_library(
    name = "blas-derivatives",
    strip_include_prefix = "Enzyme",
    tbl_outs = [(
        ["-gen-blas-derivatives"],
        "Enzyme/BlasDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/InstructionDerivatives.td",
    deps = [":BlasDerivativesTdFiles"],
)

gentbl_cc_library(
    name = "blas-attributor",
    strip_include_prefix = "Enzyme",
    tbl_outs = [(
        ["-update-blas-declarations"],
        "Enzyme/BlasAttributor.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/InstructionDerivatives.td",
    deps = [":BlasDerivativesTdFiles"],
)

gentbl_cc_library(
    name = "blas-typeanalysis",
    strip_include_prefix = "Enzyme",
    tbl_outs = [(
        ["-gen-blas-typeanalysis"],
        "Enzyme/BlasTA.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/InstructionDerivatives.td",
    deps = [":BlasDerivativesTdFiles"],
)

gentbl_cc_library(
    name = "blas-diffuseanalysis",
    strip_include_prefix = "Enzyme",
    tbl_outs = [(
        ["-gen-blas-diffuseanalysis"],
        "Enzyme/BlasDiffUse.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/InstructionDerivatives.td",
    deps = [":BlasDerivativesTdFiles"],
)

cc_library(
    name = "EnzymeCacheUtility",
    srcs = [
        "Enzyme/CacheUtility.cpp",
        "Enzyme/MustExitScalarEvolution.cpp",
    ],
    hdrs = glob(
        [
            "Enzyme/*.h",
            "Enzyme/TypeAnalysis/*.h",
        ],
        exclude = ["Enzyme/AdjointGenerator.h"],
    ),
    copts = [
        "-Wno-unused-variable",
        "-Wno-return-type",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
        "@llvm-project//llvm:TransformUtils",
        "@llvm-project//llvm:config",
    ],
)

cc_library(
    name = "EnzymeTypeAnalysis",
    srcs = [
        "Enzyme/TypeAnalysis/TypeAnalysis.cpp",
        "Enzyme/TypeAnalysis/TypeTree.cpp",
    ],
    hdrs = glob(
        [
            "Enzyme/*.h",
            "Enzyme/TypeAnalysis/*.h",
        ],
        exclude = ["Enzyme/AdjointGenerator.h"],
    ),
    copts = [
        "-Wno-unused-variable",
        "-Wno-return-type",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":blas-typeanalysis",
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Demangle",
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
        "@llvm-project//llvm:TransformUtils",
        "@llvm-project//llvm:config",
    ],
)

cc_library(
    name = "EnzymePreserveNVVM",
    srcs = [
        "Enzyme/PreserveNVVM.cpp",
    ],
    hdrs = glob(
        [
            "Enzyme/*.h",
            "Enzyme/TypeAnalysis/*.h",
        ],
        exclude = ["Enzyme/AdjointGenerator.h"],
    ),
    copts = [
        "-Wno-unused-variable",
        "-Wno-return-type",
        "-DENZYME_ENABLE_NVVM_ATTRIBUTION=0",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
        "@llvm-project//llvm:TransformUtils",
        "@llvm-project//llvm:config",
    ],
)

cc_library(
    name = "EnzymeDiffCore",
    srcs = [
        "Enzyme/ActivityAnalysis.cpp",
        "Enzyme/CallDerivatives.cpp",
        "Enzyme/DiffeGradientUtils.cpp",
        "Enzyme/DifferentialUseAnalysis.cpp",
        "Enzyme/EnzymeLogic.cpp",
        "Enzyme/FunctionUtils.cpp",
        "Enzyme/GradientUtils.cpp",
        "Enzyme/InstructionBatcher.cpp",
        "Enzyme/TraceGenerator.cpp",
        "Enzyme/TraceInterface.cpp",
        "Enzyme/TraceUtils.cpp",
        "Enzyme/Utils.cpp",
    ],
    hdrs = glob([
        "Enzyme/*.h",
        "Enzyme/TypeAnalysis/*.h",
    ]),
    copts = [
        "-Wno-unused-variable",
        "-Wno-return-type",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":binop-derivatives",
        ":blas-attributor",
        ":blas-derivatives",
        ":blas-diffuseanalysis",
        ":call-derivatives",
        ":inst-derivatives",
        ":intr-derivatives",
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Demangle",
        "@llvm-project//llvm:IPO",
        "@llvm-project//llvm:InstCombine",
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Scalar",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
        "@llvm-project//llvm:TransformUtils",
        "@llvm-project//llvm:config",
    ],
)

cc_library(
    name = "EnzymeStatic",
    srcs = glob(
        [
            "Enzyme/*.cpp",
            "Enzyme/TypeAnalysis/*.cpp",
            "Enzyme/Clang/EnzymeClang.cpp",
        ],
        exclude = [
            "Enzyme/eopt.cpp",
            "Enzyme/TypeAnalysis/TypeAnalysis.cpp",
            "Enzyme/TypeAnalysis/TypeTree.cpp",
            "Enzyme/CacheUtility.cpp",
            "Enzyme/MustExitScalarEvolution.cpp",
            "Enzyme/ActivityAnalysis.cpp",
            "Enzyme/EnzymeLogic.cpp",
            "Enzyme/Utils.cpp",
            "Enzyme/FunctionUtils.cpp",
            "Enzyme/GradientUtils.cpp",
            "Enzyme/DiffeGradientUtils.cpp",
            "Enzyme/DifferentialUseAnalysis.cpp",
            "Enzyme/InstructionBatcher.cpp",
            "Enzyme/TraceGenerator.cpp",
            "Enzyme/TraceUtils.cpp",
            "Enzyme/TraceInterface.cpp",
            "Enzyme/CallDerivatives.cpp",
        ],
    ),
    hdrs = glob(
        [
            "Enzyme/*.h",
            "Enzyme/TypeAnalysis/*.h",
        ],
        exclude = ["Enzyme/AdjointGenerator.h"],
    ) + ["Enzyme/Clang/bundled_includes.h"],
    copts = [
        "-DENZYME_RUNPASS=1",
        "-DENZYME_VERSION_MAJOR=0",
        "-DENZYME_VERSION_MINOR=0",
        "-DENZYME_VERSION_PATCH=79",
        "-Wno-unused-variable",
        "-Wno-return-type",
    ],
    data = ["@llvm-project//clang:builtin_headers_gen"],
    includes = [
        "Enzyme/Clang",  # for bundled_includes.h
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":EnzymeCacheUtility",
        ":EnzymeDiffCore",
        ":EnzymeTypeAnalysis",
        ":bundled-includes",
        "@llvm-project//clang:ast",
        "@llvm-project//clang:basic",
        "@llvm-project//clang:driver",
        "@llvm-project//clang:frontend",
        "@llvm-project//clang:frontend_tool",
        "@llvm-project//clang:lex",
        "@llvm-project//clang:sema",
        "@llvm-project//clang:serialization",
        "@llvm-project//llvm:AggressiveInstCombine",
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Demangle",
        "@llvm-project//llvm:IPO",
        "@llvm-project//llvm:IRReader",
        "@llvm-project//llvm:InstCombine",
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Plugins",
        "@llvm-project//llvm:Scalar",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:TargetParser",
        "@llvm-project//llvm:TransformUtils",
        "@llvm-project//llvm:config",
    ],
    alwayslink = 1,
)

# Modified from llvm_driver_cc_binary since that can't be used
# outside of llvm tree
expand_template(
    name = "_gen_enzyme-clang",
    out = "enzyme-clang-driver.cpp",
    substitutions = {
        "@TOOL_NAME@": "clang",
        "@INITLLVM_ARGS@": ", /*InstallPipeSignalExitHandler=*/true, /*NeedsPOSIXUtilitySignalHandling=*/true",
    },
    template = "@llvm-project//llvm:cmake/modules/llvm-driver-template.cpp.in",
)

cc_binary(
    name = "enzyme-clang",
    srcs = ["enzyme-clang-driver.cpp"],
    copts = [
        "-Wno-implicit-fallthrough",
        "-Wno-error=frame-larger-than=",
        "-Denzyme_clang_main=clang_main",
    ],
    deps = [
        ":EnzymeStatic",
        "@llvm-project//clang:clang-driver",
        "@llvm-project//llvm:Support",
    ],
)

genrule(
    name = "bundled-includes",
    srcs = glob(["include/**"]) + ["scripts/bundle-includes.sh"],
    outs = ["Enzyme/Clang/bundled_includes.h"],
    cmd = "$(location :scripts/bundle-includes.sh) $(location :include/enzyme/enzyme) $@",
)

genrule(
    name = "gen_enzyme-clang++",
    srcs = [":enzyme-clang"],
    outs = ["enzyme-clang++"],
    cmd = "cp $< $@",
    output_to_bindir = 1,
)

cc_binary(
    name = "enzyme-opt",
    srcs = ["Enzyme/eopt.cpp"],
    deps = [
        ":EnzymeStatic",
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:opt-driver",
    ],
)

td_library(
    name = "LLVMExtDialectTdFiles",
    srcs = [
        "Enzyme/MLIR/Dialect/LLVMExt/Dialect.td",
    ],
    includes = ["."],
    deps = [
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfaces",
    ],
)

td_library(
    name = "EnzymeDialectTdFiles",
    srcs = [
        "Enzyme/MLIR/Dialect/Dialect.td",
        "Enzyme/MLIR/Dialect/EnzymeEnums.td",
    ],
    includes = ["."],
    deps = [
        "@llvm-project//mlir:ArithOpsTdFiles",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:LoopLikeInterfaceTdFiles",
        "@llvm-project//mlir:MemorySlotInterfacesTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
        "@llvm-project//mlir:ViewLikeInterfaceTdFiles",
    ],
)

td_library(
    name = "ImpulseDialectTdFiles",
    srcs = [
        "Enzyme/MLIR/Dialect/Impulse/Dialect.td",
        "Enzyme/MLIR/Dialect/Impulse/ImpulseEnums.td",
    ],
    includes = ["."],
    deps = [
        ":EnzymeDialectTdFiles",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:LoopLikeInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
        "@llvm-project//mlir:ViewLikeInterfaceTdFiles",
    ],
)

cc_library(
    name = "LLVMExtDialect",
    srcs = [
        "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtDialect.cpp",
        "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOps.cpp",
    ],
    hdrs = [
        "Enzyme/MLIR/Dialect/LLVMExt/LLVMExt.h",
    ],
    strip_include_prefix = "Enzyme/MLIR",
    visibility = ["//visibility:public"],
    deps = [
        ":LLVMExtIncGen",
        "@llvm-project//mlir:LLVMDialect",
    ],
)

gentbl_cc_library(
    name = "LLVMExtIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOps.cpp.inc",
        ),
        (
            [
                "-gen-dialect-decls",
                "-dialect=llvm_ext",
            ],
            "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOpsDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=llvm_ext",
            ],
            "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOpsDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOps.td",
    deps = [
        ":LLVMExtDialectTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

gentbl_cc_library(
    name = "EnzymeOpsIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Enzyme/MLIR/Dialect/EnzymeOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Enzyme/MLIR/Dialect/EnzymeOps.cpp.inc",
        ),
        (
            [
                "-gen-dialect-decls",
                "-dialect=enzyme",
            ],
            "Enzyme/MLIR/Dialect/EnzymeOpsDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=enzyme",
            ],
            "Enzyme/MLIR/Dialect/EnzymeOpsDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/EnzymeOps.td",
    deps = [":EnzymeDialectTdFiles"],
)

td_library(
    name = "EnzymePassesTdFiles",
    srcs = [
    ],
    deps = [
        "@llvm-project//mlir:PassBaseTdFiles",
    ],
)

gentbl_cc_library(
    name = "EnzymePassesIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            [
                "-gen-pass-decls",
                "-name=Enzyme",
            ],
            "Enzyme/MLIR/Passes/Passes.h.inc",
        ),
        (
            [
                "-gen-pass-capi-header",
                "--prefix=Enzyme",
            ],
            "Enzyme/MLIR/Passes/Passes.capi.h.inc",
        ),
        (
            [
                "-gen-pass-capi-impl",
                "--prefix=Enzyme",
            ],
            "Enzyme/MLIR/Passes/Passes.capi.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Passes/Passes.td",
    deps = [":EnzymePassesTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeTypesIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-typedef-decls"],
            "Enzyme/MLIR/Dialect/EnzymeOpsTypes.h.inc",
        ),
        (
            ["-gen-typedef-defs"],
            "Enzyme/MLIR/Dialect/EnzymeOpsTypes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/EnzymeOps.td",
    deps = [":EnzymeDialectTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeEnumsIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-enum-decls"],
            "Enzyme/MLIR/Dialect/EnzymeEnums.h.inc",
        ),
        (
            ["-gen-enum-defs"],
            "Enzyme/MLIR/Dialect/EnzymeEnums.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/EnzymeEnums.td",
    deps = [":EnzymeDialectTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeAttributeInterfacesIncGen",
    tbl_outs = [
        (
            ["-gen-attr-interface-decls"],
            "Enzyme/MLIR/Dialect/EnzymeAttributeInterfaces.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/EnzymeOps.td",
    deps = [":EnzymeDialectTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeAttributesIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            [
                "-gen-attrdef-decls",
                "-attrdefs-dialect=enzyme",
            ],
            "Enzyme/MLIR/Dialect/EnzymeAttributes.h.inc",
        ),
        (
            [
                "-gen-attrdef-defs",
                "-attrdefs-dialect=enzyme",
            ],
            "Enzyme/MLIR/Dialect/EnzymeAttributes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/EnzymeOps.td",
    deps = [":EnzymeDialectTdFiles"],
)

gentbl_cc_library(
    name = "ImpulseOpsIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.cpp.inc",
        ),
        (
            [
                "-gen-dialect-decls",
                "-dialect=impulse",
            ],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOpsDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=impulse",
            ],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOpsDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.td",
    deps = [":ImpulseDialectTdFiles"],
)

gentbl_cc_library(
    name = "ImpulseTypesIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-typedef-decls"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOpsTypes.h.inc",
        ),
        (
            ["-gen-typedef-defs"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOpsTypes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.td",
    deps = [":ImpulseDialectTdFiles"],
)

gentbl_cc_library(
    name = "ImpulseEnumsIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-enum-decls"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseEnums.h.inc",
        ),
        (
            ["-gen-enum-defs"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseEnums.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/Impulse/ImpulseEnums.td",
    deps = [":ImpulseDialectTdFiles"],
)

gentbl_cc_library(
    name = "ImpulseAttributesIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            [
                "-gen-attrdef-decls",
                "-attrdefs-dialect=impulse",
            ],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseAttributes.h.inc",
        ),
        (
            [
                "-gen-attrdef-defs",
                "-attrdefs-dialect=impulse",
            ],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseAttributes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.td",
    deps = [":ImpulseDialectTdFiles"],
)

gentbl_cc_library(
    name = "ImpulseAttributeInterfacesIncGen",
    tbl_outs = [
        (
            ["-gen-attr-interface-decls"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseAttributeInterfaces.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.td",
    deps = [":ImpulseDialectTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeTypeInterfacesIncGen",
    strip_include_prefix = "Enzyme",
    tbl_outs = [
        (
            ["--gen-type-interface-decls"],
            "Enzyme/MLIR/Interfaces/AutoDiffTypeInterface.h.inc",
        ),
        (
            ["--gen-type-interface-defs"],
            "Enzyme/MLIR/Interfaces/AutoDiffTypeInterface.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Interfaces/AutoDiffTypeInterface.td",
    deps = [":EnzymeDialectTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeOpInterfacesIncGen",
    strip_include_prefix = "Enzyme",
    tbl_outs = [
        (
            ["--gen-op-interface-decls"],
            "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.h.inc",
        ),
        (
            ["--gen-op-interface-defs"],
            "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.td",
    deps = [":EnzymeDialectTdFiles"],
)

td_library(
    name = "OffsetViewInterfaceTdFiles",
    srcs = ["Enzyme/MLIR/Interfaces/OffsetViewInterface.td"],
    includes = ["."],
    deps = ["@llvm-project//mlir:ViewLikeInterfaceTdFiles"],
)

gentbl_cc_library(
    name = "OffsetViewInterfaceIncGen",
    strip_include_prefix = "Enzyme",
    tbl_outs = [
        (
            ["--gen-op-interface-decls"],
            "Enzyme/MLIR/Interfaces/OffsetViewInterface.h.inc",
        ),
        (
            ["--gen-op-interface-defs"],
            "Enzyme/MLIR/Interfaces/OffsetViewInterface.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Interfaces/OffsetViewInterface.td",
    deps = [":OffsetViewInterfaceTdFiles"],
)

td_library(
    name = "ImplementationsCommonTdFiles",
    srcs = [
        "Enzyme/MLIR/Implementations/Common.td",
    ],
)

gentbl_cc_library(
    name = "affine-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/AffineDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/AffineDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "linalg-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/LinalgDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/LinalgDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "arith-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/ArithDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/ArithDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "complex-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/ComplexDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/ComplexDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "llvm-ext-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/LLVMExtDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/LLVMExtDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "llvm-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/LLVMDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/LLVMDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "nvvm-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/NVVMDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/NVVMDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "scf-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/SCFDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/SCFDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "cf-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/CFDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/CFDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "memref-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/MemRefDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/MemRefDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "math-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/MathDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/MathDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "func-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/FuncDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/FuncDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "enzyme-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/EnzymeDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/EnzymeDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

cc_library(
    name = "EnzymeMLIR",
    srcs = glob([
        "Enzyme/MLIR/Dialect/*.cpp",
        "Enzyme/MLIR/Dialect/Impulse/*.cpp",
        "Enzyme/MLIR/Passes/*.cpp",
        "Enzyme/MLIR/Interfaces/*.cpp",
        "Enzyme/MLIR/Analysis/*.cpp",
        "Enzyme/MLIR/Implementations/*.cpp",
        "Enzyme/MLIR/Target/*.cpp",
    ]),
    hdrs = glob([
        "Enzyme/MLIR/Dialect/*.h",
        "Enzyme/MLIR/Dialect/Impulse/*.h",
        "Enzyme/MLIR/Passes/*.h",
        "Enzyme/MLIR/Interfaces/*.h",
        "Enzyme/MLIR/Analysis/*.h",
        "Enzyme/MLIR/Implementations/*.h",
        "Enzyme/MLIR/Target/*.h",
        "Enzyme/EnzymeCallMarkers.h",
        "Enzyme/PassUtils.h",
        "Enzyme/Utils.h",
        "Enzyme/TypeAnalysis/*.h",
    ]),
    includes = [
        "Enzyme",
        "Enzyme/MLIR",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":OffsetViewInterfaceIncGen",
        ":EnzymeAttributeInterfacesIncGen",
        ":EnzymeAttributesIncGen",
        ":EnzymeEnumsIncGen",
        ":EnzymeOpInterfacesIncGen",
        ":EnzymeOpsIncGen",
        ":EnzymePassesIncGen",
        ":EnzymeTypeInterfacesIncGen",
        ":EnzymeTypesIncGen",
        ":ImpulseAttributeInterfacesIncGen",
        ":ImpulseAttributesIncGen",
        ":ImpulseEnumsIncGen",
        ":ImpulseOpsIncGen",
        ":ImpulseTypesIncGen",
        ":LLVMExtDialect",
        ":affine-derivatives",
        ":arith-derivatives",
        ":cf-derivatives",
        ":complex-derivatives",
        ":enzyme-derivatives",
        ":func-derivatives",
        ":linalg-derivatives",
        ":llvm-derivatives",
        ":llvm-ext-derivatives",
        ":math-derivatives",
        ":memref-derivatives",
        ":nvvm-derivatives",
        ":scf-derivatives",
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Demangle",
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TargetParser",
        "@llvm-project//llvm:TransformUtils",
        "@llvm-project//llvm:config",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:AffineUtils",
        "@llvm-project//mlir:Analysis",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ArithUtils",
        "@llvm-project//mlir:AsyncDialect",
        "@llvm-project//mlir:BytecodeOpInterface",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:CastInterfaces",
        "@llvm-project//mlir:ComplexDialect",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:ConversionPasses",
        "@llvm-project//mlir:DataLayoutInterfaces",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:FunctionInterfaces",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InliningUtils",
        "@llvm-project//mlir:LLVMCommonConversion",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:LinalgDialect",
        "@llvm-project//mlir:LinalgInterfaces",
        "@llvm-project//mlir:LinalgStructuredOpsIncGen",
        "@llvm-project//mlir:LinalgTransforms",
        "@llvm-project//mlir:LoopLikeInterface",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:MemorySlotInterfaces",
        "@llvm-project//mlir:NVVMDialect",
        "@llvm-project//mlir:OpenMPDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Rewrite",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:ShapeDialect",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:ToLLVMIRTranslation",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:Transforms",
        "@llvm-project//mlir:ViewLikeInterface",
    ],
)

cc_library(
    name = "CInterface",
    srcs = ["Enzyme/MLIR/Integrations/c/EnzymeMLIR.cpp"],
    hdrs = [
        "Enzyme/MLIR/Integrations/c/EnzymeMLIR.h",
        "Enzyme/MLIR/Integrations/c/EnzymeMLIRPasses.h",
    ],
    includes = ["Enzyme/MLIR"],
    visibility = ["//visibility:public"],
    deps = [
        ":EnzymeMLIR",
        ":EnzymePassesIncGen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:CAPIIRObjects",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
    alwayslink = True,
)

cc_binary(
    name = "enzymemlir-opt",
    srcs = ["Enzyme/MLIR/enzymemlir-opt.cpp"],
    includes = ["Enzyme/MLIR"],
    visibility = ["//visibility:public"],
    deps = [
        ":EnzymeMLIR",
        ":LLVMExtDialect",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:AffineTransforms",
        "@llvm-project//mlir:AllPassesAndDialects",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:AsyncDialect",
        "@llvm-project//mlir:ComplexDialect",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:ConversionPasses",
        "@llvm-project//mlir:DLTIDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:LLVMIRTransforms",
        "@llvm-project//mlir:LinalgDialect",
        "@llvm-project//mlir:LinalgTransforms",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:MlirOptLib",
        "@llvm-project//mlir:NVVMDialect",
        "@llvm-project//mlir:OpenMPDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:Transforms",
    ],
)

cc_library(
    name = "PoseidonHerbie",
    srcs = [
        "Poseidon/Support/CacheKey.cpp",
        "Poseidon/Techniques/Algebraic/HerbieRun.cpp",
    ],
    hdrs = [
        "Poseidon/Support/CacheKey.h",
        "Poseidon/Support/Options.def",
        "Poseidon/Support/Options.h",
        "Poseidon/Techniques/Algebraic/HerbieRun.h",
    ],
    includes = ["Poseidon"],
    # No Herbie is configured at build time: run-herbie takes herbie-binary.
    local_defines = ['POSEIDON_HERBIE_DEFAULT_BINARY=\\"\\"'],
    deps = ["@llvm-project//llvm:Support"],
)

# Poseidon's solver and cost table, which read no LLVM IR.
cc_library(
    name = "PoseidonSolve",
    srcs = [
        "Poseidon/Core/NumberFormat.cpp",
        "Poseidon/Core/Unit.cpp",
        "Poseidon/Model/CostTable.cpp",
        "Poseidon/Solve/DP.cpp",
    ],
    hdrs = [
        "Poseidon/Core/ErrorMoment.h",
        "Poseidon/Core/FPNode.h",
        "Poseidon/Core/NumberFormat.def",
        "Poseidon/Core/NumberFormat.h",
        "Poseidon/Core/Session.h",
        "Poseidon/Core/Technique.h",
        "Poseidon/Core/Unit.h",
        "Poseidon/Model/CostTable.h",
        "Poseidon/Solve/DP.h",
        "Poseidon/Support/Diagnostics.h",
        "Poseidon/Targets/MathLibrary.h",
    ],
    includes = ["Poseidon"],
    deps = [
        ":PoseidonHerbie",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Support",
    ],
)

gentbl_cc_library(
    name = "PoseidonPassesIncGen",
    strip_include_prefix = "Poseidon/MLIR",
    tbl_outs = [
        (
            [
                "-gen-pass-decls",
                "-name=Poseidon",
            ],
            "Poseidon/MLIR/Passes.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Poseidon/MLIR/Passes.td",
    deps = ["@llvm-project//mlir:PassBaseTdFiles"],
)

cc_library(
    name = "PoseidonMLIR",
    srcs = [
        "Poseidon/MLIR/ArithMathFPCore.cpp",
        "Poseidon/MLIR/Chains.cpp",
        "Poseidon/MLIR/HerbieResults.cpp",
        "Poseidon/MLIR/PoseidonProfile.cpp",
        "Poseidon/MLIR/Precision.cpp",
        "Poseidon/MLIR/PrecisionSolve.cpp",
        "Poseidon/MLIR/PoseidonRewrite.cpp",
    ],
    hdrs = [
        "Poseidon/MLIR/Chains.h",
        "Poseidon/MLIR/FPCoreInterface.h",
        "Poseidon/MLIR/HerbieResults.h",
        "Poseidon/MLIR/Passes.h",
        "Poseidon/MLIR/Precision.h",
        "Poseidon/MLIR/PrecisionSolve.h",
    ],
    includes = ["Poseidon/MLIR"],
    deps = [
        # By repository name: where Poseidon is built from a second copy of
        # this repository, next to the @enzyme it is used with, it uses that
        # one's dialect.
        "@enzyme//:EnzymeMLIR",
        ":PoseidonHerbie",
        ":PoseidonPassesIncGen",
        ":PoseidonSolve",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LinalgDialect",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:Pass",
    ],
)

exports_files(["run_lit.sh"])

refresh_compile_commands(
    name = "refresh_compile_commands",
    targets = [":enzymemlir-opt"],
)
