MPICC = mpicc

MPI_TARGETS = poly csr

all: $(MPI_TARGETS)



poly : ./Ex_1/ex_1.c
	$(MPICC) -o ./ex_1 ./Ex_1/ex_1.c

csr : ./Ex_2/ex_2.c
	$(MPICC) -o ./ex_2 ./Ex_2/ex_2.c

###################################
# RUN MPI					      #
###################################

run-poly:
	python3 script1.py --program ex_1 --degrees 10000 100000 --procs 1 2 4 8 --output mpi.txt  


run-csr:
	python3 script2.py --program ./ex_2 --rows 1000 10000 --procs 1 2 4 8 --sparsity 0 25 50 75 99 --loops 10 20 --output mpi2.txt

run-all: run-poly run-csr


################################### 
# CLEAN                           #
###################################

clean:
	rm -f ./ex_*

.PHONY: all run-all clean 
