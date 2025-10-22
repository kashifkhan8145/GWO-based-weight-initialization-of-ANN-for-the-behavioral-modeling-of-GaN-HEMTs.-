Got it. That context is key—it clarifies the *application* (GaN HEMTs) and the *method* (GWO for initialization, not full training).

Here is the updated README.md, which now accurately reflects this purpose.

-----

# GWO-Based ANN Weight Initialization for GaN HEMT Behavioral Modeling

This repository contains the MATLAB implementation for **GWO-based weight initialization of an Artificial Neural Network (ANN)** for the **behavioral modeling of GaN HEMT S-parameters**.

The project uses the Grey Wolf Optimizer (GWO) to find a high-quality set of initial weights and biases, which are then **fine-tuned** using standard MATLAB training functions. This hybrid approach aims to improve model accuracy and avoid poor local minima often encountered with random initialization.

The GWO implementation is based on the research by Seyedali Mirjalili:

> S. Mirjalili, "How effective is the Grey Wolf optimizer in training multi-layer perceptrons," *Applied Intelligence*, 2015.

-----

## 🧠 Project Overview

The core of this project is to find an optimal behavioral model for GaN HEMT S-parameters. This is achieved in a two-stage **hybrid training** process:

1.  **Stage 1: GWO for Weight Initialization**

      * The problem is framed to find the best *initial* weights and biases for the ANN.
      * **Solution:** A single vector (dimension **491**) representing all weights and biases.
      * **Fitness Function:** The Mean Squared Error (MSE) of the ANN's predictions on the training data (`GWO_NN.m`).
      * **Optimizer:** The Grey Wolf Optimizer (`GWO.m`), which searches for a near-optimal solution vector.

2.  **Stage 2: Fine-Tuning**

      * The best solution vector (`Best_NN`) found by GWO is used to programmatically set the initial weights and biases of a standard MATLAB `feedforwardnet` object.
      * This pre-initialized network is then **fine-tuned** using the built-in `train` function (`Final_NN.m`) to achieve the final, optimized model.

### Neural Network Architecture

The FFNN architecture is defined in `My_FNN.m` and `Final_NN.m` as a **4-10-20-10-1** network:

  * **Inputs:** 4 features (e.g., Vgs, Vds, Temperature, Frequency)
  * **Hidden Layer 1:** 10 neurons (`logsig`/`tanh` activation)
  * **Hidden Layer 2:** 20 neurons (`logsig`/`tanh` activation)
  * **Hidden Layer 3:** 10 neurons (`logsig`/`tanh` activation)
  * **Output Layer:** 1 neuron (predicting a single S-parameter component)

Total parameters (weights + biases): (4\*10 + 10) + (10\*20 + 20) + (20\*10 + 10) + (10\*1 + 1) = **491**.

-----

## 📊 Methodology & Data

The workflow is executed by the `main.m` script and follows these steps:

1.  **Initialization:** The `main.m` script sets the GWO parameters:

      * `SearchAgents_no = 50`
      * `Max_iteration = 15`
      * `dim = 491` (total NN parameters)
      * `lb = -1`, `ub = 1` (bounds for weights/biases)

2.  **Optimization:**

      * `GWO.m` is called, which manages the optimization loop.
      * In each iteration, `GWO.m` evaluates each search agent (wolf) by calling the fitness function `GWO_NN.m`.
      * `GWO_NN.m` loads the `dataset.csv`, prepares and normalizes the training data.
      * It calls `My_FNN.m` (the raw forward pass) to get the network's output for the current agent's weights.
      * It returns the MSE, which GWO uses to update the Alpha, Beta, and Delta wolves.
      * This repeats for `Max_iteration` iterations, and the best solution vector (`Best_NN`) is returned.

3.  **Final Training & Evaluation:**

      * The `Best_NN` vector is passed to `Final_NN.m`.
      * `Final_NN.m` defines the dataset splits:
          * **Training Set:** Data from groups 25, 50, 75, 100, 150.
          * **Testing Set (Interpolation/Extrapolation):** Data from groups 125, 175.
          * **Extrapolation Set:** Data from group 175 only.
      * It builds a `feedforwardnet` object and assigns the GWO-found weights and biases.
      * This GWO-initialized network is then **fine-tuned** using the standard `train` function.
      * Finally, it calculates and displays comprehensive performance metrics: **MSE**, **MAE**, and **R-Squared** for the training, testing, and extrapolation sets, as well as the **Mean Relative Error (MRE)** for each group.

-----

## 📁 Repository Structure

  * `main.m`: The main executable script. Run this file to start the process.
  * `GWO.m`: The core implementation of the Grey Wolf Optimizer algorithm.
  * `initialization.m`: A helper function to initialize the starting positions of the search agents.
  * `GWO_NN.m`: The objective (fitness) function for the GWO. It loads data, runs the raw NN, and calculates the MSE.
  * `My_FNN.m`: Defines the 4-10-20-10-1 FFNN architecture and computes the forward pass for a given set of weights.
  * `Final_NN.m`: Takes the best solution from GWO, builds/initializes the final model, fine-tunes it, and performs a detailed performance evaluation.
  * `dataset.csv`: (Not included) The source data file, which must be present in the root directory.

-----

## 🚀 How to Run

1.  Ensure you have MATLAB (and the Deep Learning Toolbox) installed.
2.  Place your `dataset.csv` file in the same directory as the `.m` scripts. The dataset is expected to have:
      * 4 input columns (features).
      * 8 output columns (S-parameters, e.g., S11 Real, S11 Img, ...).
      * A column (index 3) used for data splitting (e.g., temperature values 25, 50, 75, etc.).
3.  **Configure the Target Output:**
      * In `GWO_NN.m`, set `S_Param` (line 30) to the column index (from 5 to 12) of the S-parameter you want to model.
      * In `Final_NN.m`, set `S_Parameters` (line 21) to the **same value** to ensure correct evaluation.
4.  Run the `main.m` script from the MATLAB command window:
    ```matlab
    main
    ```
5.  The script will run the GWO optimization, displaying the MSE at each iteration.
6.  Upon completion, the final performance metrics (MSE, MAE, R², MRE) will be available in the MATLAB workspace.

-----

## 📜 Citation & Author

This code is an implementation of the work by **Seyedali Mirjalili**.

  * **Homepage:** `http://www.alimirjalili.com`
  * **e-Mail:** `ali.mirjalili@gmail.com`

If you use this code in your research, please cite the original paper:

```
@article{mirjalili2015grey,
  title={How effective is the Grey Wolf optimizer in training multi-layer perceptrons},
  author={Mirjalili, Seyedali},
  journal={Applied Intelligence},
  pages={1--16},
  year={2015},
  publisher={Springer},
  doi={10.1007/s10489-014-0645-7}
}
```
