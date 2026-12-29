/*
 * prof.cpp — stack/heap SRAM peak tracking
 */
#include "Utils/prof.h"
#include <cstdint>

extern "C" {
extern char _sdata;   /* start of .data in RAM */
extern char _ebss;    /* end of .bss */
extern char _end;     /* start of heap (= end of ._user_heap_stack reserve start) */
extern char end;      /* alias used by sysmem.c */
extern char _estack;  /* top of stack */
}

#ifndef PROF_STACK_CANARY
#define PROF_STACK_CANARY 0xA5A5A5A5u
#endif

static uint32_t s_heap_peak = 0;
static char* s_heap_end = nullptr;

static uint32_t* stack_paint_lo(void)
{
	/* Paint from just after reserved heap floor toward current SP. */
	return reinterpret_cast<uint32_t*>(
	    (reinterpret_cast<uintptr_t>(&_end) + 0x200u + 7u) & ~7u); /* after min heap-ish */
}

void prof_heap_note(char* heap_end)
{
	s_heap_end = heap_end;
	const uint32_t used =
	    static_cast<uint32_t>(heap_end - &end);
	if (used > s_heap_peak) {
		s_heap_peak = used;
	}
}

void prof_init(void)
{
	/* Stack canary paint: [_paint_lo, current_SP) */
	uint32_t* lo = stack_paint_lo();
	uint32_t sp;
	__asm volatile("mov %0, sp" : "=r"(sp));
	uint32_t* hi = reinterpret_cast<uint32_t*>((sp & ~7u) - 64u);
	if (hi > lo) {
		for (uint32_t* p = lo; p < hi; ++p) {
			*p = PROF_STACK_CANARY;
		}
	}

	s_heap_end = &end;
	s_heap_peak = 0;
}

uint32_t prof_static_bytes(void)
{
	return static_cast<uint32_t>(
	    reinterpret_cast<uintptr_t>(&_ebss) -
	    reinterpret_cast<uintptr_t>(&_sdata));
}

uint32_t prof_heap_used_bytes(void)
{
	if (s_heap_end == nullptr) {
		return 0;
	}
	return static_cast<uint32_t>(s_heap_end - &end);
}

uint32_t prof_heap_peak_bytes(void)
{
	return s_heap_peak;
}

uint32_t prof_stack_used_bytes(void)
{
	uint32_t* lo = stack_paint_lo();
	uint32_t* p = lo;
	uint32_t sp;
	__asm volatile("mov %0, sp" : "=r"(sp));
	uint32_t* hi = reinterpret_cast<uint32_t*>(sp & ~7u);

	while (p < hi && *p == PROF_STACK_CANARY) {
		++p;
	}
	/* Used stack is from first overwritten word up to _estack */
	return static_cast<uint32_t>(
	    reinterpret_cast<uintptr_t>(&_estack) - reinterpret_cast<uintptr_t>(p));
}

uint32_t prof_sram_peak_bytes(void)
{
	const uint32_t static_bytes = prof_static_bytes();
	const uint32_t stack_peak = prof_stack_used_bytes();
	const uint32_t heap_peak = prof_heap_peak_bytes();
	return static_bytes + heap_peak + stack_peak;
}
