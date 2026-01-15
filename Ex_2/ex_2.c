#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <stdbool.h>
#include "./helpers.h"

#define SEED 42



int main(int argc, char *argv[]) {


    ///////////////////////////////
    //  Initialization of MPI    //
    ///////////////////////////////
    
    
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

    ///////////////////////////////////////
    ////                               ////
    ////      argument management      ////
    ////                               ////
    ///////////////////////////////////////

    if(argc < 7) {
        if(rank==0) printf("Usage: %s -s <sparsity> -l <loops> -r <row>\n", argv[0]);
        MPI_Finalize();
        return 0;
    }

    long row = 0, sparsity = 0, loop = 0;

    for(int i = 0; i < argc; i++){

        if(strcmp(argv[i],"-r") == 0) {
            row = atol(argv[i+1]);
        }

        if(strcmp(argv[i],"-s") == 0) {
            sparsity = atol(argv[i+1]);
        }

        if(strcmp(argv[i],"-l") == 0) {
            loop = atol(argv[i+1]);
        }
    }

    srand(SEED);

    int **matrix = NULL;
    int *vector = NULL;
    int *A=NULL, *JA=NULL, *IA=NULL;
    long nnz = 0;

    double t0, transform_to_CSR_time, communication_time, multiplication_time, serial_time, dense_time;



    if(rank == 0){


        matrix = generate_sparse_square_matrix(row, sparsity);              // implement the matrix
        vector = generate_vector(row);                                      // implement the vector 

        
        nnz = 0;
        for(long i = 0; i < row; i++){                                      // find amount of non zero values

            for(long j = 0; j < row; j++){

                if(matrix[i][j]!=0) {
                    nnz++;
                }
            }
        }

        A = malloc(nnz * sizeof(int));
        JA = malloc(nnz * sizeof(int));
        IA = malloc((row + 1) * sizeof(int));

        t0 = MPI_Wtime();
        transform_to_CSR(matrix, A, JA, IA, row);                           // rank 0 transforms the matrix from dense to CSR format 
        transform_to_CSR_time = MPI_Wtime() - t0;
    }

    MPI_Barrier(MPI_COMM_WORLD);                                            // barrier for correct timestamp


    if(rank == 0){
        
        t0 = MPI_Wtime();
    }

    MPI_Bcast(&nnz, 1, MPI_LONG, 0, MPI_COMM_WORLD);                        // broadcast nnz to make it known to every proc
    
    if(rank != 0){
        
        vector = malloc(row * sizeof(int));
        
        A = malloc(nnz * sizeof(int));
        JA = malloc(nnz * sizeof(int));
        IA = malloc((row + 1) * sizeof(int));
    }

    
    
    MPI_Bcast(vector, row, MPI_INT, 0, MPI_COMM_WORLD);                     // all processes need the tota vector and the IA
    MPI_Bcast(IA, row+1, MPI_INT, 0, MPI_COMM_WORLD);


    if(rank == 0){

        communication_time = MPI_Wtime() - t0;
    }

    //////////////////////////
    //   row partitioning   //
    //////////////////////////


    int *row_counts = malloc(size * sizeof(int));
    int *row_displs = malloc(size * sizeof(int));

    int chunk = row / size;
    int rem   = row % size;

    for (int i = 0; i < size; i++) {                                        // make work fairly destributed
        row_counts[i] = chunk + (i < rem ? 1 : 0);
        row_displs[i] = i * chunk + (i < rem ? i : rem);
    }

    int local_rows = row_counts[rank];
    int row_start  = row_displs[rank];

    /////////////////////////
    //  find local nnzs   //
    /////////////////////////

    int *nnz_counts = malloc(size * sizeof(int));
    int *nnz_displs = malloc(size * sizeof(int));

    for (int i = 0; i < size; i++) {
        int s = row_displs[i];
        int e = s + row_counts[i];
        nnz_counts[i] = IA[e] - IA[s];
        nnz_displs[i] = IA[s];
    }

    int local_nnz = nnz_counts[rank];


    int *localA = malloc(local_nnz*sizeof(int));
    int *localJA = malloc(local_nnz*sizeof(int));
    int *localIA = malloc((local_rows+1)*sizeof(int));

    MPI_Barrier(MPI_COMM_WORLD);
    if(rank == 0){
        
        t0 = MPI_Wtime();
    }

    ////////////////////////////////////////////
    // send the rest of the info to the ranks //
    ////////////////////////////////////////////

    MPI_Scatterv(A,  nnz_counts, nnz_displs, MPI_INT,
             localA, local_nnz, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Scatterv(JA, nnz_counts, nnz_displs, MPI_INT,
             localJA, local_nnz, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0){

        communication_time += (MPI_Wtime() - t0);
    }

             
    for(int i = 0; i <= local_rows; i++){
        localIA[i] = IA[row_start + i] - IA[row_start];
    }

    ///////////////////////
    // MPI CSR multiply  //
    ///////////////////////


    int *vector_csr = malloc(row*sizeof(int));
    int *local_result = malloc(local_rows*sizeof(int));
    int *result_csr = NULL;

    if(rank == 0) {

        result_csr = malloc(row*sizeof(int));
    }

    memcpy(vector_csr, vector, row*sizeof(int));

    t0 = MPI_Wtime();

    for(long l = 0; l < loop; l++){

        multiply_CSR_local(localA, localJA, localIA, vector_csr, local_result, local_rows);
        MPI_Gatherv(local_result, local_rows, MPI_INT, result_csr, row_counts, row_displs, MPI_INT, 0, MPI_COMM_WORLD);

        
        if(l < loop - 1){                                                       // prepare next loop 

            if(rank==0) memcpy(vector_csr, result_csr, row*sizeof(int));
            MPI_Bcast(vector_csr, row, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }
    multiplication_time = MPI_Wtime() - t0;


    /////////////////////////
    // MPI dense multiply  //
    /////////////////////////

    int *dense_counts = malloc(size * sizeof(int));
    int *dense_displs = malloc(size * sizeof(int));

    for(int i = 0; i < size; i++){
        dense_counts[i] = row_counts[i] * row;
        dense_displs[i] = row_displs[i] * row;
    }

    int *local_dense = malloc(local_rows * row * sizeof(int));

    int *dense_flat = NULL;

    ////////////////////////////////
    // make the dense matrix flat //
    ////////////////////////////////

    if(rank == 0){

        dense_flat = malloc(row * row * sizeof(int));
        for(int i = 0; i < row; i++){
            memcpy(&dense_flat[i * row], matrix[i], row * sizeof(int));
        }
    }

    MPI_Scatterv(dense_flat, dense_counts, dense_displs, MPI_INT, local_dense, local_rows * row, MPI_INT, 0, MPI_COMM_WORLD);

    int *vector_dense = malloc(row * sizeof(int));
    int *result_dense = NULL;

    if(rank == 0){
        result_dense = malloc(row * sizeof(int));
    }

    memcpy(vector_dense, vector, row * sizeof(int));

    t0 = MPI_Wtime();

    for(long l = 0; l < loop; l++){

        multiply_dense_local(local_dense, vector_dense, local_result, local_rows, row);

        MPI_Gatherv(local_result, local_rows, MPI_INT, result_dense, row_counts, row_displs, MPI_INT, 0, MPI_COMM_WORLD);

        if(l < loop - 1){                                                   // prepare for next loop
            if(rank == 0){
                memcpy(vector_dense, result_dense, row * sizeof(int));
            }
            MPI_Bcast(vector_dense, row, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }

    dense_time = MPI_Wtime() - t0;


    if(rank == 0){
        // printf("[MPI Dense] multiply time: %f sec\n", dense_time);

        if(!check_results_equality(result_csr, result_dense, row)){
            // printf("COrrecrs\n");
            exit(1);
        }
            
    }

    ///////////////////////////
    // Serial CSR multiply   //
    ///////////////////////////

    int *vector_serial = malloc(row*sizeof(int));
    int *serial_result = malloc(row*sizeof(int));

    memcpy(vector_serial, vector, row*sizeof(int));

    if(rank == 0){

        t0 = MPI_Wtime();

        for(long l = 0; l < loop; l++){

            int *temp = multiply_CSR_serial(A, JA, IA, vector_serial, row);
            memcpy(serial_result, temp, row*sizeof(int));

            if(l < loop - 1){                                       // prepare for next loop

                memcpy(vector_serial, temp, row*sizeof(int));
            }
            free(temp);
        }

        serial_time = MPI_Wtime() - t0;

        if(!check_results_equality(serial_result, result_csr, row)){
            exit(2);
        }

        double total_CSR = communication_time + transform_to_CSR_time + multiplication_time;
        double total_with_dense = total_CSR + dense_time;
        
        printf("[RESULT] const = %f, commun = %f, CSR = %f, total_CSR = %f, t_with_desnse = %f, serial = %f, rows = %ld, sparsity = %ld, loops = %ld, procs = %d\n",transform_to_CSR_time, communication_time, multiplication_time, total_CSR, total_with_dense, serial_time, row, sparsity, loop, size );
    }

    /////////////////
    // free memory //
    /////////////////

    free(vector);
    free(A);
    free(JA);
    free(IA);

    free(row_counts);
    free(row_displs);

    free(nnz_counts);
    free(nnz_displs);

    free(localA);
    free(localJA);
    free(localIA);

    free(vector_csr);
    free(local_result);

    free(dense_counts);
    free(dense_displs);
    free(local_dense);

    free(vector_dense);

    free(vector_serial);
    free(serial_result);

    if(rank == 0){
        for(int i = 0; i < row; i++){
            free(matrix[i]);
        }
        free(matrix);

        free(result_csr);
        free(result_dense);
        free(dense_flat);
    }


    MPI_Finalize();
    return 0;
}
