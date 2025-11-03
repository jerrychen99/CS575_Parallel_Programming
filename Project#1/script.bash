#!/bin/bash
#number of threads:
for t in 1 2 4 6 8
do
    for n in 100 1000 10000 50000 100000
    do
        g++ Proj1.cpp -DNUMT=$t -DNUMTRIALS=$n -o proj -lm -fopenmp
        ./proj
    done
done