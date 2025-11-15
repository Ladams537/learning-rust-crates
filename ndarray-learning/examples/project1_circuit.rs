use ndarray::prelude::*;
use ndarray_linalg::Solve;

fn main() {
    println!("---");
    println!("Running Project 1: Circuit Solver");
    println!("Solving for currents in a 2-mesh circuit.");
    println!("---");

    // 1. Define circuit parameters
    let r1 = 100.0; // Ohms
    let r2 = 50.0;
    let r3 = 200.0;
    
    let v1 = 10.0; // Volts
    let v2 = 5.0;

    // 2. Create the resistance matrix 'A'
    // A = | R1+R2   -R2   |
    //     | -R2     R2+R3 |
    let a: Array2<f64> = arr2(&[
        [r1 + r2, -r2],
        [-r2, r2 + r3],
    ]);

    // 3. Create the voltage vector 'b'
    // b = | V1  |
    //     | -V2 |
    let b: Array1<f64> = arr1(&[v1, -v2]);

    // 4. Print the problem
    println!("Solving Ax = b\n");
    println!("Resistance Matrix A = \n{}\n", a);
    println!("Voltage Vector b = \n{}\n", b);

    // 5. Solve the system
    // This will find the vector 'x' (currents i1, i2)
    // .solve() returns a Result, so we .unwrap() it.
    // This will panic if the matrix 'A' is singular (not solvable).
    let x = a.solve(&b).unwrap();

    // 6. Print the results
    println!("---");
    println!("Solution x (Currents):");
    println!("i_1 = {:.3} A", x[0]); // {:.3} formats to 3 decimal places
    println!("i_2 = {:.3} A", x[1]);
    println!("---");
}