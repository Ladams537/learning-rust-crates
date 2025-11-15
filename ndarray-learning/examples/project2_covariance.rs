use ndarray::prelude::*;
use ndarray::{Axis, Array2};

fn print_matrix(name: &str, matrix: &Array2<f64>) {
    println!("{} = \n{:?}\n", name, matrix);
}
fn main () {
    println!("Running Project 2: Covariance Matrix\n");

    let data: Array2<f64> = arr2(&[
        [1.0, 2.0, 0.0],
        [2.0, 3.1, 1.0],
        [3.0, 3.9, 2.2],
        [4.0, 5.1, 3.0],
        [5.0, 6.0, 4.1],
    ]);

    // print_matrix("Original Data (D)", &data);
    let nrows = data.nrows() as f64;
    
    let mean_per_sensor = data.mean_axis(Axis(0)).unwrap();
    println!("Mean per sensor: {:?}\n", mean_per_sensor);

    let demeaned_data = &data - &mean_per_sensor;
    print_matrix("Centered Data (D)", &demeaned_data);

    let covariance_matrix = demeaned_data.t()
        .dot(&demeaned_data) / (nrows - 1.0);
    print_matrix("Covariance Matrix (S)", &covariance_matrix);

    // --- 4. Interpret the Results ---
    println!("--- Interpretation ---");
    println!("C[0, 1] = {:.3} (Cov(S1, S2))", covariance_matrix[[0, 1]]);
    println!("C[0, 2] = {:.3} (Cov(S1, S3))", covariance_matrix[[0, 2]]);
    println!("C[1, 2] = {:.3} (Cov(S2, S3))", covariance_matrix[[1, 2]]);
    println!("\nThe large positive values show that all three sensors are \
    //           strongly and positively correlated, as expected!");
}