/*
 * prof.h — lightweight SRAM peak estimate
 */
#ifndef UTILS_PROF_H_
#define UTILS_PROF_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Paint unused stack with a canary pattern and reset heap tracking. */
void prof_init(void);

/** Linked .data + .bss footprint in SRAM (bytes). */
uint32_t prof_static_bytes(void);

/**
 * Peak SRAM used so far (bytes), approximate:
 *   (.data + .bss) + peak heap + peak stack
 */
uint32_t prof_sram_peak_bytes(void);

/** Current stack usage from high-water mark (bytes). */
uint32_t prof_stack_used_bytes(void);

/** Current / peak heap from _sbrk (bytes). */
uint32_t prof_heap_used_bytes(void);
uint32_t prof_heap_peak_bytes(void);

/** Notify profiler of current heap end (called from _sbrk). */
void prof_heap_note(char* heap_end);

#ifdef __cplusplus
}
#endif

#endif /* UTILS_PROF_H_ */
