# Ascend Tutorial

## Introduction

Ascend fully supports using and developing verl. This document comprehensively introduces how to use verl on Huawei Ascend NPUs.

Last updated: 05/14/2026.

## Directory structure

```text
zh/
├── get_start/                     # Quick start guide
├── feature_support/               # Feature support description
├── model_support/                 # Model support description
├── dev_guide/                     # Development guide
├── faq/                           # Frequently asked questions
└── contribution_guide/            # Community contribution guide
```

## Latest News

- [verl-ascend-recipe repository created](https://github.com/verl-project/verl-ascend-recipe) - Added Ascend recipe
- [verl on Ascend 2026Q2 roadmap](https://github.com/verl-project/verl/issues/5526) - 2026Q2 roadmap released

## Quick Start

- [Ascend Image Guide](./get_start/dockerfile_build_guidance.rst) - Build and use a Docker image for the Ascend environment  
- [Ascend Installation Guide](./get_start/install_guidance.rst) - Customize the verl installation on Ascend NPU                                                    
- [Ascend Quick Start Guide](./get_start/quick_start.rst) - Quickly get started with running verl on Ascend NPU

## Feature Support

- [Training Configuration Parameters and Metrics Description](./dev_guide/model_dev/parameter_and_metrics.md) - List of supported verl framework features and parameters
- [NPU Advanced Features Guide](./feature_support/npu_advance_features.md) - Description of common NPU-related features and environment variables

## Model Support Description

- [NPU Model and Algorithm Support](./model_support/model_and_algorithm_support.md) - List of supported models/algorithms
- [Best Practice Examples](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/zh/model_support/examples) - Best practices and model deployment examples

## Development Guide

- [Model Development](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/zh/dev_guide/model_dev)
    - [Model Migration to NPU Guide](./dev_guide/model_dev/transfer_to_npu_guide.md) - Model migration guide
    - [Training Configuration Parameters and Metrics Description](./dev_guide/model_dev/parameter_and_metrics.md) - Training parameters and metrics
    - [Model Evaluation](./dev_guide/model_dev/evaluation.md) - Model evaluation guide
- [Precision Debugging](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/zh/dev_guide/precision_analysis)
    - [Precision Alignment Guide](./dev_guide/precision_analysis/precision_alignment.md) - Precision alignment guide
    - [Precision Debugger](../en/dev_guide/precision_analysis/precision_debugger.md) - Precision issue troubleshooting tool
- [Performance Tuning](https://github.com/verl-project/verl/tree/main/docs/ascend_tutorial/zh/dev_guide/performance)
    - [Ascend Performance Analysis Guide](./dev_guide/performance/ascend_performance_analysis_guide.md) - Performance analysis guide
    - [Ascend Performance Tuning Guide](./dev_guide/performance/perf_tuning_on_ascend.rst) - Performance tuning guide
    - [Profiling Collection Guide](./dev_guide/performance/ascend_profiling.rst) - Profiling tool usage guide

## Support and Feedback

If you encounter any issues during use, you can get help through the following methods:

1. Check the [NPU FAQ](./faq/faq.rst)
2. Submit an issue in GitHub Issues
3. Contact Ascend technical support

## Contributing Guide

- [verl Community Contribution](https://github.com/verl-project/verl/blob/main/CONTRIBUTING.md) - verl community contribution guide
- [NPU-CI Addition Guide](./contribution_guide/ascend_ci_guide.rst) - CI configuration and testing in the Ascend environment

## Related Resources

- [verl official documentation](https://verl.readthedocs.io/)
- [Ascend Developer Community](https://www.hiascend.com/)
