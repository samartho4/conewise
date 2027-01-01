# Finding circuits: the MIB benchmark

The circuit track of the [Mechanistic Interpretability Benchmark](https://github.com/aaronmueller/MIB) asks for nine
circuits per task and model, with at most 0.1% to 50% of all edges. Every other edge carries the activation of a
counterfactual prompt. *Faithfulness* says how much of the model's logit difference is left: 1 is all of it, 0 is none.
Two scores summarise the nine values:

- **CMD**, the area between faithfulness and 1. Lower is better, and 0 means that the circuits behave like the model.
- **CPR**, the area under faithfulness. Higher is better, and there is no upper limit: a circuit may do the task more
  strongly than the model does.

The two want different circuits, so there is one search for each. If you want to explain a model, look at CMD.

## Public test split

All twelve pairs of a model and a task. IOI is the names task, ARC the AI2 Reasoning Challenge. A dash means that an entry
has no circuits for a pair.

### CMD (lower is better)

<!-- OVERVIEW-CMD -->
| | **conewise** | [Ray edge exchange](https://huggingface.co/GardienNova/mib-ray-edge-exchange) | [ATLAS-RELIC](https://huggingface.co/Phoenix-ATLAS-RELIC/atlas-relic-mib-circuits) | [MIDAS-CD](https://huggingface.co/midas-attribution/midas-mib-circuits) | [Response-calibrated matching](https://huggingface.co/FugeCantabile/mib-response-calibrated-circuits) | [Espalier](https://huggingface.co/espalier-benchmark/espalier-mib-submission) | [IterReLin, faithful version](https://huggingface.co/WhyNotZJ/mib-circuits-reline) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-2, IOI | **0.0049** | 0.0087 | 0.0139 | 0.0154 | 0.0102 | 0.0116 | 0.0346 |
| Qwen2.5-0.5B, IOI | 0.0043 | 0.0080 | 0.0072 | 0.0109 | 0.0071 | 0.0095 | **0.0011** |
| Qwen2.5-0.5B, multiple choice | **0.0010** | 0.0035 | 0.0582 | 0.0695 | 0.0035 | 0.0675 | 0.0046 |
| Gemma 2 2B, IOI | **0.0015** | 0.0043 | 0.0134 | 0.0424 | – | – | – |
| Gemma 2 2B, multiple choice | **0.0016** | 0.0021 | 0.0200 | 0.0351 | – | – | – |
| Gemma 2 2B, ARC Easy | **0.0019** | 0.0057 | 0.0172 | 0.0309 | – | – | – |
| Llama 3.1 8B, IOI | **0.0020** | 0.0025 | 0.0068 | 0.0124 | – | – | – |
| Llama 3.1 8B, multiple choice | **0.0019** | 0.0157 | 0.0230 | 0.1611 | – | – | – |
| Llama 3.1 8B, addition | **0.0008** | 0.0012 | 0.0026 | 0.0022 | – | – | – |
| Llama 3.1 8B, subtraction | **0.0004** | 0.0010 | 0.0030 | 0.0038 | – | – | – |
| Llama 3.1 8B, ARC Easy | **0.0023** | 0.0080 | 0.0572 | 0.1889 | – | – | – |
| Llama 3.1 8B, ARC Challenge | **0.0039** | 0.0130 | 0.0541 | 0.1549 | – | – | – |
| *Average of all twelve* | **0.0022** | 0.0061 | 0.0231 | 0.0606 | – | – | – |
<!-- /OVERVIEW-CMD -->

<details>
<summary>All sizes, with 95% intervals</summary>

The columns with percentages are the faithfulness of the nine circuits.

<!-- CMD -->
**GPT-2, IOI** (1,000 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0049 | 0.0042 to 0.0055 | 0.507 | 0.978 | 0.955 | 0.977 | 0.971 | 0.981 | 0.994 | 1.010 | 0.999 |
| Ray edge exchange | 0.0087 | 0.0080 to 0.0095 | 0.167 | 0.772 | 0.848 | 0.936 | 0.901 | 0.969 | 0.995 | 1.010 | 1.003 |
| Response-calibrated matching | 0.0102 | 0.0091 to 0.0117 | 0.122 | 0.385 | 0.909 | 0.907 | 0.892 | 0.967 | 0.974 | 1.002 | 1.004 |
| Espalier | 0.0116 | 0.0109 to 0.0125 | 0.012 | 0.196 | 0.457 | 0.804 | 1.029 | 1.000 | 0.971 | 0.991 | 1.003 |
| ATLAS-RELIC | 0.0139 | 0.0130 to 0.0148 | 0.107 | 0.230 | 0.617 | 0.782 | 1.069 | 0.977 | 0.955 | 0.992 | 1.003 |
| MIDAS-CD | 0.0154 | 0.0133 to 0.0174 | 0.055 | 0.243 | 0.573 | 0.850 | 1.031 | 0.981 | 0.979 | 0.970 | 0.996 |
| IterReLin, faithful version | 0.0346 | 0.0260 to 0.0429 | 0.679 | 0.822 | 0.872 | 0.885 | 0.896 | 0.893 | 0.893 | 0.961 | 0.973 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0038 against Ray edge exchange (-0.0047 to -0.0030); -0.0053 against Response-calibrated matching (-0.0069 to -0.0042); -0.0067 against Espalier (-0.0079 to -0.0057); -0.0090 against ATLAS-RELIC (-0.0101 to -0.0079); -0.0298 against IterReLin, faithful version (-0.0380 to -0.0211); -0.0105 against MIDAS-CD (-0.0125 to -0.0085).

**Qwen2.5-0.5B, IOI** (1,000 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IterReLin, faithful version | 0.0011 | 0.0003 to 0.0080 | 0.982 | 1.005 | 1.005 | 1.005 | 1.005 | 1.001 | 1.001 | 1.001 | 1.001 |
| **conewise** | 0.0043 | 0.0034 to 0.0051 | 0.864 | 0.930 | 0.942 | 0.963 | 0.967 | 0.993 | 1.004 | 0.991 | 0.999 |
| Response-calibrated matching | 0.0071 | 0.0054 to 0.0087 | 0.447 | 0.637 | 0.959 | 0.991 | 0.946 | 0.984 | 0.993 | 0.989 | 0.997 |
| ATLAS-RELIC | 0.0072 | 0.0063 to 0.0084 | 0.310 | 0.425 | 0.702 | 0.888 | 1.009 | 0.995 | 0.975 | 0.998 | 0.997 |
| Ray edge exchange | 0.0080 | 0.0068 to 0.0092 | 0.679 | 0.947 | 0.929 | 0.912 | 0.950 | 0.981 | 0.971 | 0.989 | 0.998 |
| Espalier | 0.0095 | 0.0086 to 0.0106 | 0.294 | 0.461 | 0.885 | 1.007 | 1.070 | 0.951 | 0.967 | 0.998 | 0.997 |
| MIDAS-CD | 0.0109 | 0.0093 to 0.0125 | 0.443 | 0.557 | 0.682 | 0.830 | 1.051 | 1.020 | 0.976 | 0.986 | 0.998 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0038 against Ray edge exchange (-0.0047 to -0.0027); -0.0028 against Response-calibrated matching (-0.0043 to -0.0013); -0.0053 against Espalier (-0.0063 to -0.0044); -0.0030 against ATLAS-RELIC (-0.0040 to -0.0021); +0.0031 against IterReLin, faithful version (-0.0040 to +0.0043); -0.0066 against MIDAS-CD (-0.0083 to -0.0050).

**Qwen2.5-0.5B, multiple choice** (50 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0010 | 0.0008 to 0.0029 | 0.996 | 1.003 | 0.988 | 0.991 | 1.012 | 1.001 | 1.005 | 1.000 | 0.999 |
| Response-calibrated matching | 0.0035 | 0.0027 to 0.0089 | 0.272 | 0.588 | 0.959 | 1.000 | 0.988 | 0.990 | 0.990 | 0.999 | 0.999 |
| Ray edge exchange | 0.0035 | 0.0018 to 0.0085 | 0.665 | 1.012 | 1.001 | 1.015 | 1.007 | 1.001 | 1.004 | 1.012 | 1.001 |
| IterReLin, faithful version | 0.0046 | 0.0004 to 0.0173 | 0.994 | 1.006 | 1.014 | 1.009 | 1.009 | 1.006 | 1.006 | 1.006 | 1.006 |
| ATLAS-RELIC | 0.0582 | 0.0522 to 0.0642 | 0.475 | 0.661 | 0.876 | 1.163 | 1.652 | 1.288 | 0.928 | 0.878 | 1.003 |
| Espalier | 0.0675 | 0.0636 to 0.0713 | 0.306 | 0.296 | 0.559 | 0.653 | 0.762 | 0.455 | 0.672 | 0.955 | 0.997 |
| MIDAS-CD | 0.0695 | 0.0633 to 0.0755 | 0.380 | 0.609 | 0.831 | 0.720 | 0.862 | 0.798 | 0.658 | 0.893 | 1.019 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0025 against Ray edge exchange (-0.0067 to +0.0000); -0.0024 against Response-calibrated matching (-0.0072 to -0.0006); -0.0665 against Espalier (-0.0698 to -0.0616); -0.0572 against ATLAS-RELIC (-0.0623 to -0.0505); -0.0036 against IterReLin, faithful version (-0.0151 to +0.0013); -0.0685 against MIDAS-CD (-0.0740 to -0.0614).

**Gemma 2 2B, IOI** (1,000 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0015 | 0.0011 to 0.0026 | 1.040 | 1.008 | 0.981 | 0.959 | 0.984 | 0.993 | 0.995 | 1.000 | 1.000 |
| Ray edge exchange | 0.0043 | 0.0035 to 0.0052 | 0.466 | 0.860 | 0.947 | 0.933 | 0.954 | 0.982 | 0.996 | 0.998 | 1.002 |
| ATLAS-RELIC | 0.0134 | 0.0126 to 0.0144 | 0.278 | 0.428 | 0.648 | 0.849 | 0.895 | 0.955 | 0.978 | 1.003 | 1.008 |
| MIDAS-CD | 0.0424 | 0.0398 to 0.0449 | 0.000 | 0.204 | 0.674 | 0.785 | 1.046 | 1.061 | 1.076 | 1.077 | 1.032 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0028 against Ray edge exchange (-0.0033 to -0.0018); -0.0120 against ATLAS-RELIC (-0.0127 to -0.0106); -0.0409 against MIDAS-CD (-0.0434 to -0.0377).

**Gemma 2 2B, multiple choice** (50 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0016 | 0.0010 to 0.0040 | 0.678 | 0.940 | 1.011 | 0.996 | 1.002 | 0.998 | 1.000 | 1.001 | 1.002 |
| Ray edge exchange | 0.0021 | 0.0020 to 0.0067 | 0.352 | 0.639 | 0.988 | 1.000 | 0.994 | 1.001 | 0.993 | 0.998 | 1.000 |
| ATLAS-RELIC | 0.0200 | 0.0180 to 0.0225 | 0.242 | 0.358 | 0.690 | 0.672 | 0.773 | 0.954 | 1.033 | 0.994 | 0.989 |
| MIDAS-CD | 0.0351 | 0.0274 to 0.0429 | 0.074 | 0.186 | 0.428 | 0.785 | 0.900 | 0.988 | 0.939 | 0.914 | 1.012 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0005 against Ray edge exchange (-0.0044 to +0.0009); -0.0184 against ATLAS-RELIC (-0.0206 to -0.0150); -0.0335 against MIDAS-CD (-0.0405 to -0.0253).

**Gemma 2 2B, ARC Easy** (1,188 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0019 | 0.0011 to 0.0032 | 0.695 | 0.878 | 0.997 | 0.994 | 1.007 | 1.002 | 1.003 | 1.001 | 1.002 |
| Ray edge exchange | 0.0057 | 0.0048 to 0.0069 | 0.411 | 0.935 | 0.989 | 0.998 | 1.000 | 1.017 | 0.996 | 0.995 | 1.008 |
| ATLAS-RELIC | 0.0172 | 0.0154 to 0.0191 | 0.300 | 0.522 | 0.785 | 0.861 | 0.940 | 1.041 | 1.066 | 1.010 | 1.011 |
| MIDAS-CD | 0.0309 | 0.0290 to 0.0327 | 0.083 | 0.211 | 0.549 | 0.906 | 0.942 | 0.854 | 0.969 | 0.960 | 1.022 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0038 against Ray edge exchange (-0.0053 to -0.0020); -0.0153 against ATLAS-RELIC (-0.0167 to -0.0136); -0.0289 against MIDAS-CD (-0.0309 to -0.0266).

**Llama 3.1 8B, IOI** (1,000 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0020 | 0.0015 to 0.0026 | 1.039 | 1.049 | 1.002 | 0.999 | 1.004 | 1.003 | 1.004 | 1.003 | 1.002 |
| Ray edge exchange | 0.0025 | 0.0019 to 0.0031 | 1.008 | 1.036 | 1.020 | 1.021 | 1.020 | 1.008 | 1.004 | 1.002 | 1.002 |
| ATLAS-RELIC | 0.0068 | 0.0063 to 0.0074 | 0.650 | 0.791 | 0.994 | 0.997 | 0.994 | 1.041 | 1.026 | 1.007 | 1.003 |
| MIDAS-CD | 0.0124 | 0.0113 to 0.0135 | 0.581 | 0.790 | 0.991 | 1.024 | 1.064 | 1.026 | 1.053 | 1.016 | 1.005 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0004 against Ray edge exchange (-0.0007 to -0.0001); -0.0048 against ATLAS-RELIC (-0.0052 to -0.0044); -0.0104 against MIDAS-CD (-0.0113 to -0.0095).

**Llama 3.1 8B, multiple choice** (50 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0019 | 0.0014 to 0.0035 | 1.007 | 0.959 | 0.962 | 0.981 | 0.976 | 1.003 | 0.998 | 1.002 | 1.001 |
| Ray edge exchange | 0.0157 | 0.0138 to 0.0186 | 0.983 | 1.006 | 0.993 | 0.981 | 1.018 | 0.905 | 0.862 | 0.997 | 1.001 |
| ATLAS-RELIC | 0.0230 | 0.0195 to 0.0298 | 1.037 | 1.138 | 1.117 | 1.078 | 0.949 | 0.918 | 0.992 | 0.946 | 0.985 |
| MIDAS-CD | 0.1611 | 0.1546 to 0.1675 | 0.614 | 0.625 | 0.673 | 0.528 | 0.675 | 0.262 | 0.544 | 0.678 | 0.948 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0138 against Ray edge exchange (-0.0164 to -0.0112); -0.0211 against ATLAS-RELIC (-0.0273 to -0.0167); -0.1592 against MIDAS-CD (-0.1653 to -0.1521).

**Llama 3.1 8B, addition** (1,000 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0008 | 0.0005 to 0.0011 | 0.988 | 0.990 | 0.987 | 0.985 | 0.996 | 0.997 | 0.998 | 0.999 | 1.000 |
| Ray edge exchange | 0.0012 | 0.0010 to 0.0016 | 0.974 | 0.992 | 0.995 | 0.990 | 0.991 | 1.000 | 0.992 | 0.998 | 1.000 |
| MIDAS-CD | 0.0022 | 0.0015 to 0.0031 | 0.938 | 0.972 | 0.975 | 0.990 | 0.984 | 0.983 | 0.998 | 0.998 | 0.999 |
| ATLAS-RELIC | 0.0026 | 0.0021 to 0.0031 | 0.920 | 0.946 | 0.973 | 0.983 | 0.969 | 0.985 | 0.994 | 0.999 | 0.999 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0004 against Ray edge exchange (-0.0008 to -0.0003); -0.0018 against ATLAS-RELIC (-0.0022 to -0.0014); -0.0014 against MIDAS-CD (-0.0022 to -0.0008).

**Llama 3.1 8B, subtraction** (1,000 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0004 | 0.0003 to 0.0008 | 0.991 | 0.994 | 0.988 | 0.990 | 0.995 | 0.998 | 0.999 | 1.000 | 1.000 |
| Ray edge exchange | 0.0010 | 0.0008 to 0.0015 | 0.971 | 0.987 | 0.981 | 0.996 | 0.989 | 1.001 | 0.996 | 0.998 | 1.000 |
| ATLAS-RELIC | 0.0030 | 0.0024 to 0.0036 | 0.909 | 0.945 | 0.956 | 0.966 | 0.960 | 0.978 | 0.997 | 0.998 | 0.999 |
| MIDAS-CD | 0.0038 | 0.0028 to 0.0049 | 0.919 | 0.951 | 0.953 | 0.959 | 0.974 | 0.984 | 0.994 | 0.995 | 0.999 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0006 against Ray edge exchange (-0.0009 to -0.0003); -0.0026 against ATLAS-RELIC (-0.0030 to -0.0020); -0.0034 against MIDAS-CD (-0.0043 to -0.0024).

**Llama 3.1 8B, ARC Easy** (1,188 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0023 | 0.0015 to 0.0032 | 0.989 | 1.005 | 0.993 | 0.996 | 0.995 | 0.986 | 0.987 | 0.998 | 1.000 |
| Ray edge exchange | 0.0080 | 0.0062 to 0.0103 | 0.992 | 1.007 | 0.991 | 0.998 | 0.820 | 1.003 | 0.988 | 0.984 | 1.000 |
| ATLAS-RELIC | 0.0572 | 0.0552 to 0.0592 | 1.181 | 1.091 | 1.172 | 1.408 | 1.471 | 0.932 | 0.777 | 0.899 | 0.989 |
| MIDAS-CD | 0.1889 | 0.1859 to 0.1921 | 0.695 | 0.747 | 0.655 | 0.743 | 0.544 | 0.371 | 0.426 | 0.484 | 0.989 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0057 against Ray edge exchange (-0.0076 to -0.0041); -0.0550 against ATLAS-RELIC (-0.0568 to -0.0531); -0.1866 against MIDAS-CD (-0.1896 to -0.1838).

**Llama 3.1 8B, ARC Challenge** (586 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0039 | 0.0025 to 0.0055 | 0.999 | 1.002 | 0.979 | 1.010 | 0.977 | 0.990 | 0.979 | 0.994 | 0.999 |
| Ray edge exchange | 0.0130 | 0.0117 to 0.0149 | 0.989 | 0.951 | 1.009 | 0.955 | 0.805 | 1.158 | 0.983 | 0.998 | 0.999 |
| ATLAS-RELIC | 0.0541 | 0.0512 to 0.0569 | 1.204 | 1.205 | 1.173 | 1.373 | 1.348 | 0.900 | 0.794 | 0.902 | 0.990 |
| MIDAS-CD | 0.1549 | 0.1509 to 0.1591 | 0.700 | 0.682 | 0.721 | 0.804 | 0.631 | 0.331 | 0.288 | 0.690 | 1.005 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0090 against Ray edge exchange (-0.0107 to -0.0077); -0.0501 against ATLAS-RELIC (-0.0526 to -0.0476); -0.1510 against MIDAS-CD (-0.1551 to -0.1470).

<!-- /CMD -->

</details>

### CPR (higher is better)

<!-- OVERVIEW-CPR -->
| | **conewise** | [MAttr](https://huggingface.co/aryaman/mattr-mib-circuits) | [IterReLin](https://huggingface.co/WhyNotZJ/mib-circuits-reline) |
| --- | ---: | ---: | ---: |
| GPT-2, IOI | **8.96** | 7.94 | 8.76 |
| Qwen2.5-0.5B, IOI | **4.68** | 4.06 | 4.42 |
| Qwen2.5-0.5B, multiple choice | **7.65** | 7.01 | 7.51 |
| Gemma 2 2B, IOI | **5.24** | 5.00 | – |
| Gemma 2 2B, multiple choice | **4.96** | 3.93 | – |
| Gemma 2 2B, ARC Easy | **5.14** | 4.04 | – |
| Llama 3.1 8B, IOI | **9.22** | 7.25 | – |
| Llama 3.1 8B, multiple choice | **8.10** | 6.23 | – |
| Llama 3.1 8B, addition | **5.88** | 4.38 | – |
| Llama 3.1 8B, subtraction | **7.12** | 4.81 | – |
| Llama 3.1 8B, ARC Easy | **9.48** | 7.33 | – |
| Llama 3.1 8B, ARC Challenge | **9.19** | 7.86 | – |
| *Average of all twelve* | **7.13** | 5.82 | – |
<!-- /OVERVIEW-CPR -->

<details>
<summary>All sizes, with 95% intervals</summary>

<!-- CPR -->
**GPT-2, IOI** (1,000 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 8.955 | 8.786 to 9.126 | 0.18 | 0.18 | 2.96 | 5.77 | 9.25 | 10.96 | 11.70 | 11.89 | 11.93 |
| IterReLin | 8.756 | 8.591 to 8.926 | 0.68 | 1.54 | 3.51 | 5.90 | 9.20 | 10.78 | 11.42 | 11.62 | 11.62 |
| MAttr | 7.943 | 7.795 to 8.096 | 0.69 | 1.64 | 3.23 | 6.46 | 8.64 | 9.99 | 10.38 | 10.42 | 10.48 |

Difference of conewise, prompt by prompt, with 95% intervals: +0.199 against IterReLin (+0.179 to +0.218); +1.013 against MAttr (+0.982 to +1.043).

**Qwen2.5-0.5B, IOI** (1,000 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 4.676 | 4.611 to 4.744 | 1.40 | 2.99 | 4.20 | 4.95 | 5.39 | 5.81 | 5.85 | 5.98 | 5.98 |
| IterReLin | 4.416 | 4.354 to 4.481 | 1.56 | 2.96 | 4.51 | 4.91 | 5.36 | 5.55 | 5.56 | 5.60 | 5.60 |
| MAttr | 4.062 | 4.007 to 4.121 | 1.69 | 3.09 | 4.39 | 4.84 | 5.12 | 5.19 | 5.20 | 5.10 | 5.08 |

Difference of conewise, prompt by prompt, with 95% intervals: +0.260 against IterReLin (+0.249 to +0.272); +0.614 against MAttr (+0.596 to +0.633).

**Qwen2.5-0.5B, multiple choice** (50 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 7.651 | 7.366 to 7.979 | 2.53 | 3.42 | 5.71 | 7.37 | 8.78 | 9.64 | 9.89 | 10.02 | 10.02 |
| IterReLin | 7.515 | 7.232 to 7.834 | 2.67 | 3.35 | 5.18 | 6.80 | 8.11 | 9.40 | 9.78 | 9.86 | 9.86 |
| MAttr | 7.006 | 6.746 to 7.302 | 2.10 | 3.72 | 5.82 | 7.55 | 8.62 | 9.27 | 9.38 | 9.19 | 8.96 |

Difference of conewise, prompt by prompt, with 95% intervals: +0.137 against IterReLin (+0.125 to +0.148); +0.645 against MAttr (+0.615 to +0.678).

**Gemma 2 2B, IOI** (1,000 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 5.240 | 5.177 to 5.305 | 0.58 | 1.89 | 5.93 | 6.53 | 6.65 | 6.68 | 6.68 | 6.69 | 6.69 |
| MAttr | 4.998 | 4.939 to 5.059 | 0.00 | 0.04 | 0.87 | 1.94 | 4.36 | 6.34 | 6.49 | 6.51 | 6.50 |

Difference of conewise, prompt by prompt, with 95% intervals: +0.241 against MAttr (+0.234 to +0.249).

**Gemma 2 2B, multiple choice** (50 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 4.956 | 4.784 to 5.145 | 0.51 | 2.40 | 4.98 | 6.02 | 6.29 | 6.30 | 6.31 | 6.31 | 6.31 |
| MAttr | 3.926 | 3.793 to 4.075 | 0.00 | 0.02 | 0.20 | 0.45 | 1.02 | 2.36 | 4.09 | 4.99 | 5.63 |

Difference of conewise, prompt by prompt, with 95% intervals: +1.030 against MAttr (+0.982 to +1.083).

**Gemma 2 2B, ARC Easy** (1,188 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 5.141 | 5.079 to 5.207 | 0.27 | 0.85 | 5.05 | 6.24 | 6.50 | 6.55 | 6.56 | 6.56 | 6.56 |
| MAttr | 4.044 | 3.997 to 4.094 | 0.12 | 0.13 | 0.42 | 0.85 | 1.24 | 2.71 | 4.03 | 5.04 | 5.86 |

Difference of conewise, prompt by prompt, with 95% intervals: +1.097 against MAttr (+1.078 to +1.117).

**Llama 3.1 8B, IOI** (1,000 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 9.224 | 9.120 to 9.327 | 6.73 | 9.32 | 10.09 | 10.83 | 11.29 | 11.64 | 11.92 | 12.08 | 12.08 |
| MAttr | 7.254 | 7.169 to 7.339 | 6.78 | 9.19 | 10.51 | 10.71 | 10.77 | 10.28 | 9.66 | 9.31 | 9.12 |

Difference of conewise, prompt by prompt, with 95% intervals: +1.970 against MAttr (+1.914 to +2.027).

**Llama 3.1 8B, multiple choice** (50 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 8.099 | 7.900 to 8.295 | 6.80 | 7.98 | 9.19 | 9.83 | 10.20 | 10.40 | 10.49 | 10.52 | 10.52 |
| MAttr | 6.230 | 6.050 to 6.407 | 4.23 | 5.50 | 7.82 | 8.73 | 9.06 | 9.05 | 8.46 | 7.91 | 7.77 |

Difference of conewise, prompt by prompt, with 95% intervals: +1.869 against MAttr (+1.771 to +1.963).

**Llama 3.1 8B, addition** (1,000 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 5.875 | 5.824 to 5.930 | 4.96 | 5.94 | 6.44 | 6.81 | 7.20 | 7.35 | 7.48 | 7.56 | 7.56 |
| MAttr | 4.381 | 4.329 to 4.435 | 4.39 | 5.62 | 6.21 | 6.26 | 6.20 | 6.12 | 5.94 | 5.51 | 5.32 |

Difference of conewise, prompt by prompt, with 95% intervals: +1.494 against MAttr (+1.456 to +1.536).

**Llama 3.1 8B, subtraction** (1,000 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 7.123 | 6.998 to 7.252 | 4.60 | 6.72 | 7.75 | 8.18 | 8.62 | 8.91 | 9.12 | 9.25 | 9.25 |
| MAttr | 4.815 | 4.712 to 4.918 | 3.41 | 5.25 | 6.49 | 6.89 | 7.02 | 6.74 | 6.41 | 6.05 | 5.94 |

Difference of conewise, prompt by prompt, with 95% intervals: +2.308 against MAttr (+2.236 to +2.385).

**Llama 3.1 8B, ARC Easy** (1,188 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 9.483 | 9.396 to 9.569 | 7.94 | 9.50 | 10.81 | 11.53 | 11.96 | 12.19 | 12.33 | 12.38 | 12.38 |
| MAttr | 7.326 | 7.264 to 7.389 | 4.83 | 5.67 | 7.96 | 9.39 | 10.03 | 10.13 | 9.95 | 9.56 | 9.24 |

Difference of conewise, prompt by prompt, with 95% intervals: +2.158 against MAttr (+2.118 to +2.195).

**Llama 3.1 8B, ARC Challenge** (586 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 9.193 | 9.067 to 9.326 | 8.03 | 9.35 | 10.65 | 11.27 | 11.66 | 11.85 | 11.94 | 11.99 | 11.99 |
| MAttr | 7.858 | 7.749 to 7.968 | 4.54 | 6.72 | 9.33 | 10.11 | 10.56 | 10.55 | 10.40 | 10.17 | 10.08 |

Difference of conewise, prompt by prompt, with 95% intervals: +1.336 against MAttr (+1.268 to +1.400).

<!-- /CPR -->

</details>

## A faster official evaluation

The official evaluator spends much of its time in two broadcast-multiply-and-sum steps of TransformerLens 2.15.
[`faster_official_eval.py`](faster_official_eval.py) replaces both with the same einsum. Evaluating three GPT-2
circuits on 40 IOI prompts took 92.9 seconds before and 16.5 after on two CPU cores, and the scores agreed to
about six digits. Not measured on a GPU. [`time_official.py`](time_official.py) is the measurement.

## Prompts that nobody has seen

The leaderboard uses a private split. For the names task, that split has names and objects that are not in the public data
([paper](https://arxiv.org/abs/2504.13151), section 2.1). So all circuits were also scored on prompts with names, objects and
nouns that occur in no public split and in none of our searches ([`unseen_prompts.py`](unseen_prompts.py)). There are 1,000
such prompts for the names task, in the sentence patterns of the public test split, and 1,000 for multiple choice (500 for
Qwen2.5).

CMD:

<!-- OVERVIEW-UNSEEN-CMD -->
| | **conewise** | [Ray edge exchange](https://huggingface.co/GardienNova/mib-ray-edge-exchange) | [ATLAS-RELIC](https://huggingface.co/Phoenix-ATLAS-RELIC/atlas-relic-mib-circuits) | [MIDAS-CD](https://huggingface.co/midas-attribution/midas-mib-circuits) | [Response-calibrated matching](https://huggingface.co/FugeCantabile/mib-response-calibrated-circuits) | [Espalier](https://huggingface.co/espalier-benchmark/espalier-mib-submission) | [IterReLin, faithful version](https://huggingface.co/WhyNotZJ/mib-circuits-reline) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-2, IOI | **0.0037** | 0.0113 | 0.0084 | 0.0099 | 0.0119 | 0.0094 | 0.2344 |
| Qwen2.5-0.5B, IOI | **0.0035** | 0.0110 | 0.0164 | 0.0121 | 0.0121 | 0.0089 | 0.0678 |
| Qwen2.5-0.5B, multiple choice | 0.0009 | 0.0040 | 0.0585 | 0.0728 | 0.0031 | 0.0719 | **0.0002** |
| Gemma 2 2B, IOI | **0.0029** | 0.0129 | 0.0178 | 0.0284 | – | – | – |
| Gemma 2 2B, multiple choice | **0.0013** | 0.0031 | 0.0222 | 0.0373 | – | – | – |
| Llama 3.1 8B, IOI | **0.0020** | 0.0130 | 0.0175 | 0.0216 | – | – | – |
| Llama 3.1 8B, multiple choice | **0.0020** | 0.0147 | 0.0236 | 0.1609 | – | – | – |
<!-- /OVERVIEW-UNSEEN-CMD -->

CPR:

<!-- OVERVIEW-UNSEEN-CPR -->
| | **conewise** | [MAttr](https://huggingface.co/aryaman/mattr-mib-circuits) | [IterReLin](https://huggingface.co/WhyNotZJ/mib-circuits-reline) |
| --- | ---: | ---: | ---: |
| GPT-2, IOI | **7.99** | 5.92 | 5.86 |
| Qwen2.5-0.5B, IOI | **4.03** | 2.65 | 3.14 |
| Qwen2.5-0.5B, multiple choice | **7.66** | 7.00 | 7.53 |
| Gemma 2 2B, IOI | **4.57** | 4.29 | – |
| Gemma 2 2B, multiple choice | **5.05** | 3.98 | – |
| Llama 3.1 8B, IOI | **7.08** | 3.91 | – |
| Llama 3.1 8B, multiple choice | **7.97** | 6.13 | – |
<!-- /OVERVIEW-UNSEEN-CPR -->

We do not know how the other circuits were trained, and some may have been chosen with the public test split in mind, as the
benchmark allows. These tables show how well circuits carry over to new words, not who has the better method.

## How the numbers were made

- **Training prompts.** For the names task and multiple choice: the sentence patterns of the public training and validation
  splits, filled with their names and objects and with new ones ([`wider_prompts.py`](wider_prompts.py)). For arithmetic and ARC:
  the public training split. Nothing that occurs in the public test split was used.
- **CMD circuits** come from `MatchSearch` and **CPR circuits** from `CircuitSearch`. [How it works](../../docs/how-it-works.md)
  explains both. For GPT-2 and Qwen2.5, the CPR search first ran on the public training split and then continued on the wider
  prompts. All settings are in [`entry.py`](entry.py) for these two models, and in [`large.py`](large.py) for the others.
- **Choosing.** Circuits and settings were chosen on held-out prompts, never on the test split.
- **Looks at the public test split.** Every circuit in the tables was scored once. Earlier versions for GPT-2 and Qwen2.5 had
  been scored before: one of each CPR set (8.84, 4.50 and 7.55), and two of the GPT-2 CMD set (0.037 and 0.023).
- **Everybody is scored with the same code.** Circuits of other submissions were downloaded between 26 and 29 December 2026 from
  the repositories that the leaderboard links to, and scored on the same prompts by [`score_submissions.py`](score_submissions.py).
- **Which other entries.** For GPT-2 and Qwen2.5, we scored all with public circuits and show the best ones. For Gemma 2 and
  Llama 3.1, we scored the entry with the highest CPR on the leaderboard (MAttr), and for CMD those that try to match the
  model and have circuits for all twelve pairs.
- **That code is not the official evaluator, but agrees with it.** See below.
- **Hardware.** GPT-2 and Qwen2.5: two CPU cores with 6 GB of memory. Gemma 2: two NVIDIA T4 GPUs, one search on each. Llama 3.1:
  two T4 GPUs together. The CMD circuits of IOI and arithmetic come from one NVIDIA L4, as do the two smallest ones of ARC
  Challenge. On the GPUs, searches and scores used float16.

To repeat it for GPT-2 and the names task:

```bash
# circuits for CMD, about 45 minutes on two cores
python benchmarks/mib/entry.py match --model gpt2 --task ioi --out circuits
# circuits for CPR, about 40 and 15 minutes
conewise bench search --model gpt2 --task ioi --objective maximise --out first/ioi_gpt2 \
    --steps 800 600 500 500 500 400 300 250 250 --checkpoint first.ckpt
python benchmarks/mib/entry.py maximise --model gpt2 --task ioi --out circuits --start first/ioi_gpt2
# scores of all submissions and of yours
python benchmarks/mib/score_submissions.py --model gpt2 --task ioi --ours circuits/abs-True/ioi_gpt2
```

Small differences are normal, because processors round differently. The first CPR search used these steps for Qwen2.5-0.5B, both
with `--batch-size 8`: `400 250 150 120 120 80 80 60 60` for the names task and `250 200 120 100 100 60 60 50 50` for multiple
choice.

## What the numbers do not show

- **They are not leaderboard scores.** The leaderboard uses its private split.
- **A high CPR is not an explanation.** Those circuits amplify the behaviour many times over.

## Agreement with the official evaluator

The scores come from the edge kernel of conewise, because the official evaluator is slow on a CPU. The two were compared on
the same prompts:

<!-- OFFICIAL -->
| circuits | prompts | official code | conewise | largest difference in faithfulness |
| --- | --- | ---: | ---: | ---: |
| GPT-2, IOI, for CMD | first 100 | 0.0038 | 0.0038 | 0.000000 |
| GPT-2, IOI, for CPR | first 100 | 9.1860 | 9.1860 | 0.000006 |
| Qwen2.5-0.5B, IOI, for CMD | first 20 | 0.0046 | 0.0046 | 0.000001 |
| Qwen2.5-0.5B, IOI, for CPR | first 20 | 4.8200 | 4.8200 | 0.000003 |
| Qwen2.5-0.5B, multiple choice, for CMD | first 10 | 0.0029 | 0.0029 | 0.000001 |
| Qwen2.5-0.5B, multiple choice, for CPR | first 10 | 7.6023 | 7.6023 | 0.000007 |
| Gemma 2 2B, IOI, for CMD | first 40 | 0.0070 | 0.0061 | 0.003 |
| Gemma 2 2B, IOI, for CPR | first 40 | 5.1173 | 5.1089 | 0.014 |
| Gemma 2 2B, multiple choice, for CMD | all 50 | 0.0012 | 0.0016 | 0.003 |
| Gemma 2 2B, multiple choice, for CPR | all 50 | 4.9487 | 4.9564 | 0.021 |
| Gemma 2 2B, ARC Easy, for CMD | first 10 | 0.0073 | 0.0093 | 0.006 |
| Gemma 2 2B, ARC Easy, for CPR | first 10 | 5.6905 | 5.6929 | 0.019 |
| Llama 3.1 8B, IOI, for CMD | first 20 | 0.0037 | 0.0035 | 0.001 |
| Llama 3.1 8B, multiple choice, for CMD | first 3 | 0.0046 | 0.0033 | 0.008 |
| Llama 3.1 8B, multiple choice, for CPR | first 3 | 8.3315 | 8.3196 | 0.031 |
| Llama 3.1 8B, subtraction, for CMD | first 5 | 0.0019 | 0.0019 | 0.004 |
| Llama 3.1 8B, subtraction, for CPR | first 5 | 6.5133 | 6.5253 | 0.028 |

The files were loaded with `Graph.from_pt`, exactly as they are published. For GPT-2 and Qwen2.5, both ran in float32. For Gemma 2
and Llama 3.1, the official code ran in bfloat16, as on the leaderboard, and conewise in float16. Rounding explains the larger
differences there: on a small Gemma 2 with random weights and equal precision, the two agree to about 0.0000001.
<!-- /OFFICIAL -->

The kernel also gives the scores that IterReLin published for its own circuits: 8.756 on GPT-2 and 7.515 on multiple choice. On
Qwen2.5-0.5B with the names task it gives 4.416, where 4.410 was published. That column was scored with bfloat16 matrix products
to save time, for all methods alike.

The official evaluator was run with two changes that do not affect its results. A product that TransformerLens computes in a
slow way was replaced by the same product as an einsum. And Llama 3.1 was loaded without folding the layer norms into the
weights, because there was no room for a second copy.
