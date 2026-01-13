#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define SEQUENTIAL_MULTIPLY_FLAG 1

// Struct to represent a polynomial
typedef struct {

    int degree;                                             // Degree of the polynomial
    int *coefficients;                                      // Array of coefficients
} Polynomial;



// Function to create a random polynomial
Polynomial* create_polynomial(int degree) {
    
    Polynomial *poly = malloc(sizeof(Polynomial));
    poly->degree = degree;
    poly->coefficients = malloc((degree + 1) * sizeof(int));
    
    for (int i = 0; i <= degree; i++) {

        // Random non-zero coefficient in range [-10, 10]
        do {
            poly->coefficients[i] = (rand() % 21) - 10;
        } while (poly->coefficients[i] == 0);
    }
    
    return poly;
}


// Sequential polynomial multiplication
Polynomial* Sequential_multiply(Polynomial *poly1, Polynomial *poly2) {
    
    int result_degree = poly1->degree + poly2->degree;
    Polynomial *result = (Polynomial*)malloc(sizeof(Polynomial));
    result->degree = result_degree;
    result->coefficients = (int*)calloc(result_degree + 1 , sizeof(int));
    
    for (int i = 0; i <= poly1->degree; i++) {
        for (int j = 0; j <= poly2->degree; j++) {
            result->coefficients[i + j] += poly1->coefficients[i] * poly2->coefficients[j];
        }
    }
    
    return result;
}



// Free memory allocated for a polynomial
void free_polynomial(Polynomial *poly) {
    
    free(poly->coefficients);
    free(poly);
}




int main(int argc, char **argv) {
    
    
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);


    ///////////////////////////////////////
    ////                               ////
    ////      argument management      ////
    ////                               ////
    ///////////////////////////////////////

    if (argc < 2) {
        if (rank == 0)
            printf("Usage: %s <degree>\n", argv[0]);
        MPI_Finalize();
        return 0;
    }

    int n = atoi(argv[1]);
    srand(time(NULL) + rank);

    Polynomial *A = NULL, *B = NULL;
    int *Acoeff = NULL, *Bcoeff = NULL;

    double t_send = 0.0, t_comp = 0.0, t_recv = 0.0, t_total;

    /////////////////////////////////////////
    // rank 0 creates and distributes data //
    /////////////////////////////////////////


    if (rank == 0) {

        A = create_polynomial(n);
        B = create_polynomial(n);
        Acoeff = A->coefficients;
        Bcoeff = B->coefficients;

    } 
    else {
        Acoeff = malloc((n + 1) * sizeof(int));
        Bcoeff = malloc((n + 1) * sizeof(int));
    }

    //////////////////////////////////////
    // broadcast data to all processes  //
    //////////////////////////////////////


    double t0 = MPI_Wtime();
    MPI_Bcast(Acoeff, n + 1, MPI_INT, 0, MPI_COMM_WORLD);           // one to many - broadcast
    MPI_Bcast(Bcoeff, n + 1, MPI_INT, 0, MPI_COMM_WORLD);
    t_send = MPI_Wtime() - t0;

    /////////////////////////////////////////
    // work division and local computation //
    /////////////////////////////////////////



    int chunk = (n + 1) / size;
    int rem   = (n + 1) % size;

    int start = rank * chunk + (rank < rem ? rank : rem);
    int count = chunk + (rank < rem ? 1 : 0);
    int end   = start + count - 1;

    int res_size = 2 * n + 1;
    int *local = calloc(res_size, sizeof(int));

    t0 = MPI_Wtime();
    for (int i = start; i <= end; i++)
        for (int j = 0; j <= n; j++)
            local[i + j] += Acoeff[i] * Bcoeff[j];
    t_comp = MPI_Wtime() - t0;

    ////////////////////////////////////////
    // gather results to rank 0 process   //
    ////////////////////////////////////////


    int *final = NULL;
    if (rank == 0)
        final = calloc(res_size, sizeof(int));

    t0 = MPI_Wtime();
    MPI_Reduce(local, final, res_size, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    t_recv = MPI_Wtime() - t0;

    t_total = t_send + t_comp + t_recv;

    //////////////////////////////

    if (rank == 0 && SEQUENTIAL_MULTIPLY_FLAG) {
        // Verify correctness with sequential multiplication
        Polynomial *seq_result = Sequential_multiply(A, B);
        int correct = 1;
        for (int i = 0; i < res_size; i++) {
            if (final[i] != seq_result->coefficients[i]) {
                correct = 0;
                break;
            }
        }
        if (!correct) {
            printf("Verification failed: Results do not match.\n");
            exit(4);
        }
        free_polynomial(seq_result);
    }

    //////////////////////////////////////
    // rank 0 prints the timing results  //
    //////////////////////////////////////


    if (rank == 0) {
        printf("[RESULT] n = %d procs = %d, send = %.6f, compute = %.6f, receive = %.6f, total = %.6f\n", n, size, t_send, t_comp, t_recv, t_total);

    }

    if (rank == 0) {
        free_polynomial(A);
        free_polynomial(B);
        free(final);
    }
    free(local);
    if (rank != 0) {
        free(Acoeff);
        free(Bcoeff);
    }


    MPI_Finalize();
    return 0;
}
