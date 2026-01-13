#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <stdbool.h>
#include "./helpers.h"

#define SEED 42

int* multiply_CSR_serial(int* A, int* JA, int* IA, int* vector, long row) {
    int* result = malloc(row * sizeof(int));
    for (long i = 0; i < row; i++) {
        result[i] = 0;
        for (long j = IA[i]; j < IA[i + 1]; j++)
            result[i] += A[j] * vector[JA[j]];
    }
    return result;
}

void multiply_CSR_local(int* localA, int* localJA, int* localIA, int* vector, int* local_result, int local_rows) {
    for (int i = 0; i < local_rows; i++) {
        local_result[                                                                                                                                                                                                                                                  i] = 0;
        for (int j = localIA[i]; j < localIA[i + 1]; j++)
            local_result[i] += localA[j] * vector[localJA[j]];
    }
}

int main(int argc, char *argv[]) {
    
    
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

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
    int *vector = malloc(row*sizeof(int));
    int *A=NULL, *JA=NULL, *IA=NULL;
    long nnz = 0;

    if(rank == 0){
        matrix = generate_sparse_square_matrix(row, sparsity);
        vector = generate_vector(row);

        // Υπολογισμός nnz
        nnz = 0;
        for(long i = 0; i < row; i++){
            for(long j = 0; j < row; j++){
                if(matrix[i][j]!=0) {
                    nnz++;
                }
            }
        }

        A = malloc(nnz * sizeof(int));
        JA = malloc(nnz * sizeof(int));
        IA = malloc((row + 1) * sizeof(int));

        transform_to_CSR(matrix, A, JA, IA, row);
    }

    MPI_Bcast(vector, row, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&nnz, 1, MPI_LONG, 0, MPI_COMM_WORLD);

    if(rank != 0){
        A = malloc(nnz * sizeof(int));
        JA = malloc(nnz * sizeof(int));
        IA = malloc((row + 1) * sizeof(int));
    }

    MPI_Bcast(IA , row + 1, MPI_INT, 0, MPI_COMM_WORLD);

    // ---------- compute row partition ----------
    int *row_counts = malloc(size * sizeof(int));
    int *row_displs = malloc(size * sizeof(int));

    int chunk = row / size;
    int rem   = row % size;

    for (int i = 0; i < size; i++) {
        row_counts[i] = chunk + (i < rem ? 1 : 0);
        row_displs[i] = i * chunk + (i < rem ? i : rem);
    }

    int local_rows = row_counts[rank];
    int row_start  = row_displs[rank];

    // ---------- Scatter CSR nnz ----------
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

    MPI_Scatterv(A,  nnz_counts, nnz_displs, MPI_INT,
             localA, local_nnz, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Scatterv(JA, nnz_counts, nnz_displs, MPI_INT,
             localJA, local_nnz, MPI_INT, 0, MPI_COMM_WORLD);


             
    for(int i = 0; i <= local_rows; i++){
        localIA[i] = IA[row_start + i] - IA[row_start];
    }

    // Δομή loop πολλαπλών επαναλήψεων όπως στην OpenMP έκδοση
    int *current = malloc(row*sizeof(int));
    memcpy(current,vector,row*sizeof(int));

    int *local_result = malloc(local_rows*sizeof(int));
    int *result = NULL;
    if(rank==0) result = malloc(row*sizeof(int));

    double t0 = MPI_Wtime();
    for(long l=0;l<loop;l++){
        // local multiplication
        multiply_CSR_local(localA,localJA,localIA,current,local_result,local_rows);

        // gather
        MPI_Gatherv(local_result, local_rows, MPI_INT,
            result, row_counts, row_displs,
            MPI_INT, 0, MPI_COMM_WORLD);


        // prepare for next loop
        if(l>0) free(current);
        if(rank==0){
            current = malloc(row*sizeof(int));
            memcpy(current,result,row*sizeof(int));
        }
        MPI_Bcast(current,row,MPI_INT,0,MPI_COMM_WORLD);
    }
    double elapsed = MPI_Wtime()-t0;

    if(rank==0){
        printf("[RESULT] MPI parallel multiply with loop: %f sec, rows: %ld, sparsity: %ld, loops: %ld, procs: %d\n",
               elapsed,row,sparsity,loop,size);
    }

    free(localA); 
    free(localJA); 
    free(localIA);
    free(local_result); 
    free(current);
    free(nnz_counts); 
    free(nnz_displs);
    free(row_counts); 
    free(row_displs);

    if(rank==0){
        free(result);
        for(long i=0;i<row;i++) free(matrix[i]);
        free(matrix);
    }
    free(A); free(JA); free(IA);
    free(vector);

    MPI_Finalize();
    return 0;
}
