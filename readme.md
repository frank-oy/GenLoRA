# Nonlinearity as Rank: Generative Low-Rank Adapters with Radial Basis Functions
![method](./image.png)
This code allows you to run GenLoRA with three models (Gemma-7B/LLaMA-3-8B/Qwen2.5-14B) on the mathematical and commonsense reasoning tasks. The code is based on [LLM_Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters). 

## Dataset 
Please download the dataset from LLM_Adapters. You need to move math_10k.json and commonsense_170k.json to the dataset directory, and then copy the dataset directory to this directory
```
git clone https://github.com/AGI-Edgerunners/LLM-Adapters
cp LLM-Adapters/ft-training_set/math_10k.json LLM-Adapters/dataset
cp LLM-Adapters/ft-training_set/commonsense_170k.json LLM-Adapters/dataset
cp -r LLM-Adapters/dataset ./
rm -r LLM-Adapters
```

## Run the Experiment
The hyperparameter settings for each method are written in the corresponding yaml file in the config directory. The config file of GenLoRA is Genlora.yaml. You can quickly run each method by specifying the corresponding yaml file, for example
```
CUDA_VISIBLE_DEVICES=0 python train_llm.py -f "config/Genlora.yaml"
```