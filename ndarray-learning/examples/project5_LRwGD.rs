use ndarray::prelude::*;
use ndarray::stack;
use rand::prelude::*;

fn main() {
    println!("Running Project 5: Linear Regression with Gradient Descent\n");

    let true_m = 2.0;
    let true_b = 1.0;
    let n_samples = 100;
    let mut rng_gen = rand::rng();

    let x_data: Array1<f64> = Array::from_shape_fn(n_samples, |_| rng_gen.random::<f64>() * 10.0);

    let y_true: Array1<f64> = &x_data * true_m
        + true_b
        + Array::from_shape_fn(n_samples, |_| (rng_gen.random::<f64>() - 0.5) * 0.5);

    let x_design: Array2<f64> = stack![Axis(1), x_data.clone(), Array::ones(n_samples)];

    let y_true_col = y_true.to_shape((n_samples, 1)).unwrap();

    // Initialise Params
    let learning_rate = 0.01;
    let n_iterations = 1000;

    let mut theta: Array2<f64> =
        Array::from_shape_fn((2, 1), |_| (rng_gen.random::<f64>() - 0.5) * 0.1);

    println!("Starting parameters (m, b):");
    println!("  m = {:.3}", theta[[0, 0]]);
    println!("  c = {:.3}\n", theta[[1, 0]]);

    for i in 0..n_iterations {
        // y_pred = x^T.θ where θ is the parameter vector
        let y_pred = x_design.dot(&theta);
        // err = actual output - target output
        let error = &y_pred - &y_true_col;
        // grad = x^T.err / N
        let gradient = x_design.t().dot(&error) / (n_samples as f64);

        theta = &theta - (learning_rate * &gradient);

        if i % 100 == 0 {
            let loss = (&error * &error).mean().unwrap();
            println!("Iter {}: Loss = {:.4}", i, loss);
        }
    }

    let final_m = theta[[0, 0]];
    let final_b = theta[[1, 0]];

    println!("\n--- Results ---");
    println!("True m = {:.3}, True b = {:.3}", true_m, true_b);
    println!("True m = {:.3}, True b = {:.3}", final_m, final_b);
}
