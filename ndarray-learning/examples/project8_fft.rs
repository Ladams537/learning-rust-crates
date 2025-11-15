use ndarray::prelude::*;
use rand::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex};
use std::f64::consts::PI;

fn main() {
    let n_samples = 10000;
    let time_len_sec = 3.0;
    // SamplingRate = number of samples / total time window
    let sampling_rate = n_samples as f64 / time_len_sec;
    let mut rng_gen = rand::rng();

    let t = Array::linspace(0.0, time_len_sec, n_samples);

    // Intialising Variables
    let noise = Array::from_shape_fn(n_samples, |_| (rng_gen.random::<f64>() - 0.5) * 2.0);
    let f_low = 1000.0;
    let f_high = 1500.0;
    let signal_low = (&t * f_low * 2.0 * PI).mapv(f64::sin);
    let signal_high = (&t * f_high * 2.0 * PI).mapv(f64::sin) * 0.5;

    // Our signal
    let x = &signal_low + &signal_high + &noise;

    println!(
        "Signal created {} samples at {:.1}Hz",
        n_samples, sampling_rate
    );

    let mut buffer: Vec<Complex<f64>> = x.iter().map(|&val| Complex { re: val, im: 0.0 }).collect();

    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(n_samples);

    fft.process(&mut buffer);

    println!("FFT computation complete. \n");

    let half_n = n_samples / 2;

    let mut magnitudes: Vec<(usize, f64)> = buffer
        .iter()
        .take(half_n) // only take first half
        .map(|c| c.norm())
        .enumerate()
        .collect();

    // Sort by magnitude: highest first
    magnitudes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    for (bin, mag) in magnitudes.iter().take(5) {
        // Convert bin number into real frequency
        // Frequency = Bin * (SamplingRate / Total Samples)
        let freq = *bin as f64 * (sampling_rate / n_samples as f64);

        println!(
            " Bin {:.5}: Freq = {:>7.1} Hz, Magnitude = {:.1}",
            bin, freq, mag
        );
    }

    //  println!("{:#?}", magnitudes);
}
