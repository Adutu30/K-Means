#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <time.h>

#define K 3
#define MAX_ITER 30

typedef struct {
    float x, y;
} Point;

float distance(Point a, Point b) {
    return sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
}

void generate_points(Point* points, int N) {
    for (int i = 0; i < N; i++) {
        points[i].x = rand() % 100;
        points[i].y = rand() % 100;
    }
}

int find_closest_cluster(Point p, Point* centroids) {
    int best = 0;
    float min_dist = distance(p, centroids[0]);
    for (int i = 1; i < K; i++) {
        float d = distance(p, centroids[i]);
        if (d < min_dist) {
            min_dist = d;
            best = i;
        }
    }
    return best;
}

void copy_points(Point* src, Point* dest, int N) {
    for (int i = 0; i < N; i++) {
        dest[i] = src[i];
    }
}

void kmeans_sequential(Point* points, Point* centroids, int* labels, int N) {
    for (int iter = 0; iter < MAX_ITER; iter++) {
        for (int i = 0; i < N; i++) {
            labels[i] = find_closest_cluster(points[i], centroids);
        }

        Point new_centroids[K] = { 0 };
        int count[K] = { 0 };

        for (int i = 0; i < N; i++) {
            int c = labels[i];
            new_centroids[c].x += points[i].x;
            new_centroids[c].y += points[i].y;
            count[c]++;
        }

        for (int i = 0; i < K; i++) {
            if (count[i] > 0) {
                centroids[i].x = new_centroids[i].x / count[i];
                centroids[i].y = new_centroids[i].y / count[i];
            }
        }
    }
}

void kmeans_openmp(Point* points, Point* centroids, int* labels, int N) {
    for (int iter = 0; iter < MAX_ITER; iter++) {
#pragma omp parallel for
        for (int i = 0; i < N; i++) {
            labels[i] = find_closest_cluster(points[i], centroids);
        }

        Point new_centroids[K] = { 0 };
        int count[K] = { 0 };

#pragma omp parallel for
        for (int i = 0; i < N; i++) {
            int c = labels[i];
#pragma omp critical
            {
                new_centroids[c].x += points[i].x;
                new_centroids[c].y += points[i].y;
                count[c]++;
            }
        }

        for (int i = 0; i < K; i++) {
            if (count[i] > 0) {
                centroids[i].x = new_centroids[i].x / count[i];
                centroids[i].y = new_centroids[i].y / count[i];
            }
        }
    }
}

int main() {
    int N;
    printf("Introdu numarul de puncte: ");
    scanf("%d", &N);

    srand((unsigned int)time(NULL));
    printf("Folosesc %d thread-uri.\n", omp_get_max_threads());

    Point* points = (Point*)malloc(N * sizeof(Point));
    Point* points_copy = (Point*)malloc(N * sizeof(Point));
    Point* centroids_seq = (Point*)malloc(K * sizeof(Point));
    Point* centroids_omp = (Point*)malloc(K * sizeof(Point));
    int* labels = (int*)malloc(N * sizeof(int));

    if (!points || !points_copy || !centroids_seq || !centroids_omp || !labels) {
        fprintf(stderr, "Eroare la alocarea memoriei!\n");
        return 1;
    }

    generate_points(points, N);
    copy_points(points, points_copy, N);

    for (int i = 0; i < K; i++) {
        centroids_seq[i] = points[i];
        centroids_omp[i] = points_copy[i];
    }

    double start, end;

    start = omp_get_wtime();
    kmeans_sequential(points, centroids_seq, labels, N);
    end = omp_get_wtime();
    printf("Timp executie secvential: %.4f secunde\n", end - start);

    start = omp_get_wtime();
    kmeans_openmp(points_copy, centroids_omp, labels, N);
    end = omp_get_wtime();
    printf("Timp executie OpenMP: %.4f secunde\n", end - start);

    free(points);
    free(points_copy);
    free(centroids_seq);
    free(centroids_omp);
    free(labels);

    return 0;
}
