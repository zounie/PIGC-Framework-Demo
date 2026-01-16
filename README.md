# PIGC-Framework-Demo
Demo code for the paper "Physics-informed geological characterization for enhanced cross-domain generalization of tunneling-induced surface settlement prediction"

**[Submitted to *Computers and Geotechnics*]**

This repository contains the demonstration code for the **Physics-Informed Geological Characterization (PIGC)** framework proposed in our research paper. The code demonstrates how to transform raw geological data into physics-informed input features (e.g., equivalent stiffness $E_{ur}$, mixed-face condition ratio $MFC_f$) for settlement prediction models.

## Authors

**Nie Zou**$^{a,c,d}$, **Hong-Zhan Cheng**$^{a,c,d}$, **Jun-Wei Xu**$^{a,c,d}$, **Yi Xu**$^{a,c,d}$, **Xuan Zhang**$^{a,c,d}$, **Zi-Han Yang**$^{b}$, **Huai-Na Wu**$^{a,c,d}$, **Ren-Peng Chen**$^{a,c,d,*}$

* $^a$ College of Civil Engineering, Hunan University, Changsha 410082, China
* $^b$ China Construction Fifth Engineering Division Corp., Ltd, Changsha 410004, China
* $^c$ Hunan Provincial Engineering Research Center of Advanced Technology and Intelligent Equipment for Underground Space Development, Changsha 410082, China
* $^d$ Key Laboratory of Building Safety and Energy Efficiency of the Ministry of Education, Changsha 410082, China

\* **Corresponding Author:** Ren-Peng Chen (chenrp@hnu.edu.cn)

## Repository Contents

* `main.py`: The core Python script containing the PIGC parameter calculation algorithms and an embedded snippet of the Hefei Metro Line 7 dataset (50 rings).

## Usage

### 1. Dependencies
The code relies only on standard scientific computing libraries. You can install them via pip:

```bash
pip install pandas numpy
``` 

### 2. Running the Demo
To execute the calculation and view the PIGC parameters (e.g., $C$, $W$, $E_{ur,a}$, $E_{ur,f}$, $MFC_f$, $HI_f$):

```bash
python main.py
