# OBGAN
A Generative Adversarial Network-Based Intelligent Layout Method for Opening Beams in Steel Frame Structures  

![graph abstract.png](other/abstract.png)

# Lib Name-Version
python                    3.11.13  
pytorch                   2.5.1   
numpy                     1.19.2  
clip                      1.0

# dataset
1. For training sets of opening beam layout drawings:
   - `datasets/train_A` store the **sources**.
   - `datasets/train_B` store the **labels**.  
   - `datasets/cond/train` store the **mask maps**.  
   - `datasets/text/train` store the **text prompts**.
2. For test sets  of opening beam layout drawings:
   - `datasets/test_A` store the **sources**.
   - `datasets/test_B` store the **labels**.  
   - `datasets/cond/test` store the **mask maps**.  
   - `datasets/text/test` store the **text prompts**.

**Note: Due to project privacy and intellectual property considerations, only a representative subset of the training dataset is publicly shared for reference.**

# Datasets directory
datasets/     &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Training dataset   
├── train_A/    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# sources  
├── train_B/    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# labels  
├── cond/train  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# mask maps  
└── text/train     &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# text conditions

datasets/     &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Testing dataset   
├── test_A/    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# sources  
├── test_B/    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# labels  
├── cond/test  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# mask maps  
└── text/test     &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# text conditions

# Training
To train generator and discriminator.
```bash
   python train.py
```

# Inference
The trained model weight files (.pth) are stored in the checkpoints directory.

To test generator.
```bash
   python test.py
```

# Visualized result
Partial visualized test results are available in the directory as follows.
  - `results/Second_BeamGAN/test_latest/images` store the different opening configurations of opening beam layout drawings.
