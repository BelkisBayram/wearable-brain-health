/* Host example: reads one sample (microvolts) per line from stdin and prints one line per second:
 *   end_second status probability_drowsy drowsy
 * Build: cc -std=c99 -O2 -Wall -Wextra example_main.c eeg_stream.c -lm -o eeg_demo
 * On a microcontroller, call eeg_push() from the ADC interrupt or sample loop instead. */
#include <stdio.h>
#include <stdlib.h>

#include "eeg_stream.h"
#include "eeg_model.h"

int main(int argc, char **argv) {
    uint32_t fs = argc > 1 ? (uint32_t)atoi(argv[1]) : 250;
    eeg_stream s;
    eeg_result r;
    float sample;
    if (eeg_init(&s, fs, &EEG_DEFAULT_MODEL) != 0) {
        fprintf(stderr, "unsupported sampling rate\n");
        return 1;
    }
    while (scanf("%f", &sample) == 1) {
        if (eeg_push(&s, sample, &r)) {
            static const char *name[] = {"rejected", "calibrating", "scored"};
            printf("%u %s %.4f %d\n", (unsigned)r.end_second, name[r.status],
                   r.status == EEG_SCORED ? r.prob_drowsy : 0.0, r.status == EEG_SCORED ? r.drowsy : 0);
        }
    }
    return 0;
}
