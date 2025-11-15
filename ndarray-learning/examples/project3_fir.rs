use ndarray::prelude::*;
use std::f64::consts::PI;
use textplots::*;
use rgb::Rgb;

fn main() {
    println!("---");
    println!("Running Project 3: 1D FIR Filter (Convolution)");
    println!("---");

    let n_samples = 200;
    let t = Array::linspace(0.0, 2.0, n_samples);

    let f1 = 1.0;
    let signal_low = (&t * f1 * 2.0 * PI).mapv(f64::sin);

    let f2 = 10.0;
    let signal_high = (&t * f2 * 2.0 * PI).mapv(f64::sin) * 0.3;
    
    let signal = &signal_low + &signal_high;
    
    let n_taps = 7;
    let taps: Vec<f64> = vec![1.0 / n_taps as f64; n_taps];
    let coeffs = Array1::from_vec(taps);

    println!("Input signal length: {}", signal.len());
    println!("Filter has {} taps.\n", coeffs.len());
    
    let mut output = Vec::new();

    for window in signal.windows(coeffs.len()) {
        let y = (&window * &coeffs).sum();
        output.push(y);
    }
    
    let output_array = Array1::from_vec(output);

    println!("--- Results ---");
    println!("Output signal length: {}", output_array.len());

    println!("\nInput (first 30 samples):");
    println!("{:.3}", signal.slice(s![..30]));

    println!("\nOutput (first 30 samples):");
    println!("{:.3}", output_array.slice(s![..30]));
    
    println!("\n(Notice the output is 'smoother' and starts with \
              smaller values than the input, as the filter 'warms up')");

    // Create (index, value) pairs for the original signal
    let signal_plot_data: Vec<(f32, f32)> = signal
        .indexed_iter() // Gets (index, &value)
        .map(|(i, &y)| (i as f32, y as f32)) // Convert to (f32, f32)
        .collect();

    // Create (index, value) pairs for the filtered output
    // We'll offset the output's x-axis by (n_taps - 1) / 2
    // to roughly center it with the input's "valid" region.
    let x_offset = ((n_taps - 1) / 2) as f32; // <--- f32
    let output_plot_data: Vec<(f32, f32)> = output_array
        .indexed_iter()
        .map(|(i, &y)| (i as f32 + x_offset, y as f32)) // <--- f32
        .collect();

    println!("\n--- Signal Plot ---");
    println!(" + : Original Signal");
    println!(" * : Filtered (Smoothed) Signal\n");

    // Create a new chart
    Chart::new(180, 60, 0.0_f32, n_samples as f32)
        .linecolorplot(&Shape::Lines(&signal_plot_data), Rgb::new(0, 0, 255))
        .linecolorplot(&Shape::Lines(&output_plot_data), Rgb::new(255, 0, 0))
        .display();

}
