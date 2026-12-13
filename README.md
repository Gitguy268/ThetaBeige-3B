---
license: apache-2.0
base_model: Nanbeige/Nanbeige4.3-3B
library_name: mlx
pipeline_tag: text-generation
language:
- en
- nl
- zh
tags:
- mlx
- nanbeige
- weight-space-learning
- structured-output
---

# ThetaBeige-3B

An independent Apple Silicon experiment in compact structured replies. [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) supplies the language model. [Theta-3B](https://huggingface.co/weightspacelabs/theta-3B) reconstructs the model’s normalization weights and supplies an extra direction for fine-tuning each layer. Inference uses a single MLX model.

[Model on Hugging Face](https://huggingface.co/Lucasgitguy-co/ThetaBeige-3B) · [Code on GitHub](https://github.com/Gitguy268/ThetaBeige-3B) · [GitHub downloads](https://github.com/Gitguy268/ThetaBeige-3B/releases)
