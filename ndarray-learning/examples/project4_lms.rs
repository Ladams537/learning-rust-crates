use ndarray::prelude::*;
use std::f64::consts::PI;
use rand::random;
use textplots::*;
use rgb::Rgb;


fn main() {
    println!("Running Project 4: LMS Filter (Multi-Tap Noise Canceller)\n"); 

    let n_samples = 2000;
    let t = Array::linspace(0.0, 3.0, n_samples);

    let desired_signal = (&t * 2.0 * PI).mapv(f64::sin);

    // b. The "noise" signal (a new random value for each sample)
    let noise = Array::from_shape_fn(n_samples, |_| (random::<f64>() - 0.5) * 2.0); // Zero-centered noise

    let input_signal = &desired_signal + &noise;

    let n_taps = 16;
    let mu = 0.01;  
    
    // Filter weights
    let mut w: Array1<f64> = Array::zeros(n_taps); 
    
    let mut filter_output: Array1<f64> = Array::zeros(n_samples);
    let mut error_signal: Array1<f64> = Array::zeros(n_samples);

    // Start from `n_taps` to have a full window of data
    for i in n_taps..n_samples {
        // Get the window of the *input* signal
        // (from i-n_taps up to (but not including) i)
        let x_window = input_signal.slice(s![i - n_taps..i]);

        let y_out = w.dot(&x_window);
        filter_output[i] = y_out;

        let error = desired_signal[i] - y_out;
        error_signal[i] = error;

        w.scaled_add(mu * error, &x_window);
    }

    println!("LMS filter converged.");
    println!("Final filter weights:\n{:.3}\n", w);

    for i in 0..200 {
        println!("Error at sample {} = {}", i, error_signal[i]);
    }

    let x_sig_plot_data: Vec<(f32, f32)> = input_signal
        .into_iter()
        .enumerate()
        .map(|(i, y)| (i as f32, y as f32))
        .collect();
    // let x_des_plot_data: Vec<(f32, f32)> = desired_signal
    //     .into_iter()
    //     .enumerate()
    //     .map(|(i, y)| (i as f32, y as f32))
    //     .collect();
    let x_out_plot_data: Vec<(f32, f32)> = filter_output
        .into_iter()
        .enumerate()
        .map(|(i, y)| (i as f32, y as f32))
        .collect();
    // let err_plot_data: Vec<(f32, f32)> = error_signal
    //     .into_iter()
    //     .enumerate()
    //     .map(|(i, y)| (i as f32, y as f32))
    //     .collect();

    Chart::new(180, 60, 0.0_f32, n_samples as f32)
        .linecolorplot(&Shape::Lines(&x_sig_plot_data), Rgb::new(0, 0, 255))
        //.linecolorplot(&Shape::Lines(&x_des_plot_data), Rgb::new(255, 0, 0))
        .linecolorplot(&Shape::Lines(&x_out_plot_data), Rgb::new(0, 255, 0))
        //.linecolorplot(&Shape::Lines(&err_plot_data), Rgb::new(255, 255, 0))
        .display();
}