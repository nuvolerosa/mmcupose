/*
 * radar_cfg.cpp
 *
 *  Created on: Jul 27, 2026
 *      Author: nuvolerosa
 */


#include "radar_cfg.h"

/*
 * Waveform: iwr6843isk_oob_hsi_32loops_25hz (60 GHz, 32 loops, 40 ms).
 * DSP knobs aligned as close as CLI allows to Python:
 *   dsp/ti-mobile-tracker_xWR6843ISK_32loops.py
 *     → inherits dsp_pipeline_cfg from ti-mobile-tracker_xWR1843.py
 *
 * Purpose: OOB detected points over UART (guiMonitor points on, LVDS off).
 */
const char* const RADAR_CFG_LINES[] = {
    "sensorStop",
    "flushCfg",
    "dfeDataOutputMode 1",
	"channelCfg 15 7 0",
	"adcCfg 2 1",
	"adcbufCfg -1 0 1 1 1",
	"lowPower 0 0",
	/* --- 1) waveform --- */
	"profileCfg 0 60 5 3 48 0 0 81 1 192 4400 0 0 30",
	"chirpCfg 0 0 0 0 0 0 0 1",
	"chirpCfg 1 1 0 0 0 0 0 4",
	"chirpCfg 2 2 0 0 0 0 0 2",
	"frameCfg 0 2 32 0 80 1 0",
	/* --- 3) purpose: UART point cloud --- */
	"guiMonitor -1 1 0 0 0 0 0",
	/* --- 2) DSP (TI-like CFAR + AoA; match Python mobile-tracker) --- */
	/* RangeCFAR: CASO, noise=8, guard=4, cyclic=0, thr=15 dB, peakGrouping=0 */
	"cfarCfg -1 0 2 8 4 3 0 15 0",
	/* DopplerCFAR: CA, noise=4, guard=2, cyclic=1, thr=15 dB, peakGrouping=0 */
	"cfarCfg -1 1 0 4 2 3 1 15 0",
	/* AoA_TI_DPU: multi_obj_enable=False */
	"multiObjBeamForming -1 0 0.5",
	/* DopplerFFT clutter_removal=True */
	"clutterRemoval -1 1",
	/* CalibDcRangeSig enabled=True, bins [-5,8], avg=256 */
	"calibDcRangeSig -1 1 -5 8 256",
	"extendedMaxVelocity -1 0",
	"bpmCfg -1 0 0 0",
	"lvdsStreamCfg -1 0 0 0",
	"compRangeBiasAndRxChanPhase 0.0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0",
	"measureRangeBiasAndRxChanPhase 0 1.5 0.2",
	"CQRxSatMonitor 0 3 4 19 0",
	"CQSigImgMonitor 0 31 4",
	"analogMonitor 0 0",
	/* AoA FoV: az ±90°, el ±45° */
	"aoaFovCfg -1 -90 90 -45 45",
	/* DopplerCFAR FoV: range 0..11.11 m, doppler ±2.04 m/s */
	"cfarFovCfg -1 0 0 11.11",
	"cfarFovCfg -1 1 -2.04 2.04",
	"calibData 0 0 0",
    "sensorStart",
};

const unsigned RADAR_CFG_LINE_COUNT = sizeof(RADAR_CFG_LINES) / sizeof(RADAR_CFG_LINES[0]);
