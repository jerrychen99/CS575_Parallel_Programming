#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define GRAIN_GROWS_PER_MONTH       12.0
#define ONE_DEER_EATS_PER_MONTH     1.0
#define AVG_PRECIP_PER_MONTH        7.0
#define AMP_PRECIP_PER_MONTH        6.0
#define RANDOM_PRECIP               2.0
#define AVG_TEMP                   60.0
#define AMP_TEMP                   20.0
#define RANDOM_TEMP                10.0
#define MIDTEMP                    40.0
#define MIDPRECIP                  10.0

unsigned int seed = 0;

int NowYear = 2025;
int NowMonth = 0;
float NowPrecip;
float NowTemp;
float NowHeight = 5.0;
int NowNumDeer = 2;
int NowNumLions = 1;

omp_lock_t Lock;
volatile int NumInThreadTeam;
volatile int NumAtBarrier;
volatile int NumGone;

float Ranf(float low, float high) {
    float r = (float)rand_r(&seed);
    return low + r * (high - low) / (float)RAND_MAX;
}

float SQR(float x) {
    return x * x;
}

void InitBarrier(int n) {
    NumInThreadTeam = n;
    NumAtBarrier = 0;
    omp_init_lock(&Lock);
}

void WaitBarrier() {
    omp_set_lock(&Lock);
    {
        NumAtBarrier++;
        if (NumAtBarrier == NumInThreadTeam) {
            NumGone = 0;
            NumAtBarrier = 0;
            while (NumGone != NumInThreadTeam - 1);
            omp_unset_lock(&Lock);
            return;
        }
    }
    omp_unset_lock(&Lock);
    while (NumAtBarrier != 0);
    #pragma omp atomic
    NumGone++;
}

void Grain() {
    while (NowYear < 2031) {
        float tempFactor = exp(-SQR((NowTemp - MIDTEMP) / 10.0));
        float precipFactor = exp(-SQR((NowPrecip - MIDPRECIP) / 10.0));
        float nextHeight = NowHeight;
        nextHeight += tempFactor * precipFactor * GRAIN_GROWS_PER_MONTH;
        nextHeight -= (float)NowNumDeer * ONE_DEER_EATS_PER_MONTH;
        if (nextHeight < 0.) nextHeight = 0.;

        WaitBarrier();
        NowHeight = nextHeight;
        WaitBarrier();
        WaitBarrier();
    }
}

void Deer() {
    while (NowYear < 2031) {
        int nextNumDeer = NowNumDeer;
        int carryingCapacity = (int)(NowHeight);
        if (nextNumDeer < carryingCapacity) nextNumDeer++;
        else if (nextNumDeer > carryingCapacity) nextNumDeer--;
        if (nextNumDeer < 0) nextNumDeer = 0;

        WaitBarrier();
        NowNumDeer = nextNumDeer;
        WaitBarrier();
        WaitBarrier();
    }
}

void Watcher() {
    while (NowYear < 2031) {
        WaitBarrier();
        WaitBarrier();

        printf("%d/%02d,%.1f,%.1f,%.1f,%d,%d\n",
               NowYear, NowMonth + 1, NowTemp, NowPrecip, NowHeight, NowNumDeer, NowNumLions);

        NowMonth++;
        if (NowMonth == 12) {
            NowMonth = 0;
            NowYear++;
        }

        float ang = (30. * (float)NowMonth + 15.) * (M_PI / 180.);
        float temp = AVG_TEMP - AMP_TEMP * cos(ang);
        NowTemp = temp + Ranf(-RANDOM_TEMP, RANDOM_TEMP);
        float precip = AVG_PRECIP_PER_MONTH + AMP_PRECIP_PER_MONTH * sin(ang);
        NowPrecip = precip + Ranf(-RANDOM_PRECIP, RANDOM_PRECIP);
        if (NowPrecip < 0.) NowPrecip = 0.;

        WaitBarrier();
    }
}

void Lion() {
    while (NowYear < 2031) {
        int nextLions = NowNumLions;
        if (NowNumDeer > 7) nextLions++;
        else if (NowNumDeer < 2 && nextLions > 0) nextLions--;

        WaitBarrier();
        NowNumLions = nextLions;
        WaitBarrier();
        WaitBarrier();
    }
}

int main() {
    omp_set_num_threads(4);
    InitBarrier(4);

    #pragma omp parallel sections
    {
        #pragma omp section
        {
            Grain();
        }
        #pragma omp section
        {
            Deer();
        }
        #pragma omp section
        {
            Watcher();
        }
        #pragma omp section
        {
            Lion();
        }
    }

    return 0;
}
