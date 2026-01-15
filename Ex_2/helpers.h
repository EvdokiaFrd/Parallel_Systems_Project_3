#pragma once
#include <stdlib.h> 
#include <stdio.h>
#include <stdbool.h>

// Prints CSR arrays
void print_CSR(int* A, int* JA, int* IA, long row) {
    long nnz = IA[row];                                 // total number of non-zero elements

    printf("A: ");                                      
    for (long i = 0; i < nnz; i++) {
        printf("%d ", A[i]);
    }
    printf("\n");

    printf("JA: ");
    for (long i = 0; i < nnz; i++) {
        printf("%d ", JA[i]);
    }
    printf("\n");

    printf("IA: ");
    for (long i = 0; i <= row; i++) {
        printf("%d ", IA[i]);
    }
    printf("\n");
}

// Prints a matrix
void print_matrix(int **matrix, long row) {
    
    for (long i = 0; i < row; i++) {
        
        for (long j = 0; j < row; j++) {
            printf("%d ", matrix[i][j]);
        }
        printf("\n");
    }
}



// Generates a sparse square matrix with given sparsity percentage
int **generate_sparse_square_matrix(long row, long sparsity_percentage) {

    int **matrix = (int **)malloc(row * sizeof(int *));                                                 // Allocate two-dimensional array
    if (!matrix) {
        printf("Memory allocation failed\n");
        exit(1);
    }

    // Allocate each row
    for (long i = 0; i < row; i++) {
        matrix[i] = (int *)malloc(row * sizeof(int));

        if (!matrix[i]) {
            printf("Memory allocation failed\n");
            exit(1);
        }
    }


    
    long total_elements = row * row;                            
    long zero_elements = (long) (total_elements * ((double) sparsity_percentage / 100));        // number of elements to be zeroed rounded down
    
    // Initialize all elements
    for (long i = 0; i < row; i++) {
        for (long j = 0; j < row; j++) {
            matrix[i][j] = rand() % (10 + 1);                                                   // values between 1 and 10
        }
    }

    
    // Randomly set elements to zero
    for (long i = 0; i < zero_elements; i++) {
        long r, c;
        
      
        long rand_index = rand() % total_elements;
        r = rand_index / row;
        c = rand_index % row;
        
        if (matrix[r][c] == 0) {
            continue;                                                                           // already zero - skip
        }
        
        matrix[r][c] = 0;
    }


    return matrix;
}



// Generates a vector with random values between 1 and 10
int* generate_vector(long row) {
    
    int *vector = (int*)malloc(row * sizeof(int));
    if (!vector) {
        printf("Memory allocation failed\n");
        exit(1);
    }

    for (long i = 0; i < row; i++) {
       vector[i] = rand() % (10 + 1);                                                       // values between 1 and 10
    }

    return vector;
}


// Compares two CSR representations for equality
bool check_CSR_equality(int* A1, int* JA1, int* IA1, int* A2, int* JA2, int* IA2, long row) {
    
    long nnz1 = IA1[row];
    long nnz2 = IA2[row];

    if (nnz1 != nnz2) {
        return false;
    }

    for (long i = 0; i < nnz1; i++) {
        if (A1[i] != A2[i] || JA1[i] != JA2[i]) {
            return false;
        }
    }

    for (long i = 0; i <= row; i++) {
        if (IA1[i] != IA2[i]) {
            return false;
        }
    }

    return true;
}



// Compares two result vectors for equality
bool check_results_equality(int* result1, int* result2, long row) {
    
    for (long i = 0; i < row; i++) {
        
        if (result1[i] != result2[i]) {
            return false;
        }
    }
    return true;
}



// Transform a dense matrix to CSR format using sequential implementation
void transform_to_CSR(int **matrix, int* A, int* JA, int* IA, long row) {
    

    long nnz = 0;                                       // number of non-zero elements
    IA[0] = 0;                                          // first element is always 0

    for (long i = 0; i < row; i++) {                    // iterate over rows

        for (long j = 0; j < row; j++) {                // iterate over columns  

            if (matrix[i][j] != 0) {                    // if element is non-zero  
                A[nnz] = matrix[i][j];                  // store non-zero value
                JA[nnz] = j;                            // store column index
                nnz++;
            }
        }

        IA[i + 1] = nnz;                                // count of non-zero elements 
    }
}


                                                                                                                                                                                                                          
int* multiply_CSR_serial(int* A, int* JA, int* IA, int* vector, long row) {

    
    int* result = malloc(row * sizeof(int));            // allocate result vector

    for (long i = 0; i < row; i++) {

        result[i] = 0;

       
        for (long j = IA[i]; j < IA[i + 1]; j++) {      // multiply non-zero elements of row i
            result[i] += A[j] * vector[JA[j]];
        }
    }

    return result;
}

void multiply_dense_local(int *local_matrix, int *vector, int *local_result, int local_rows,int row){
    
    for(int i = 0; i < local_rows; i++){

        local_result[i] = 0;
        for(int j = 0; j < row; j++){

            local_result[i] += local_matrix[i * row + j] * vector[j];
        }
    }
}




void multiply_CSR_local(int* localA, int* localJA, int* localIA, int* vector, int* local_result, int local_rows) {
    
    for (int i = 0; i < local_rows; i++) {
        
        local_result[                                                                                                                                                                                                                                                  i] = 0;
        for (int j = localIA[i]; j < localIA[i + 1]; j++){          // multiply non-zero elements of local row i
            local_result[i] += localA[j] * vector[localJA[j]];
        }
            
    }
}


