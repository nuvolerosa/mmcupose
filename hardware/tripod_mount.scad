/*
    Tripod support plate
    ────────────────────
    Holds, side by side and coplanar:

      • STM32F746G-DISCO             80.00 x 130.00 mm
      • MMWAVEICBOOST + xWR6843ISK   70.00 x 134.62 mm

    The ISK radar module bolts onto the ICBOOST carrier (their hole patterns
    match exactly), so it needs no fixing of its own and is drawn here only
    to check clearance.

    Board geometry comes from manufacturer fabrication data, not measurement:
      STM32   : ST mechanical drawing, Figure 5
      ICBOOST : PROC074B.GM1 outline + PROC074B-RoundHoles.TXT drill file
      ISK     : PROC073D ODB++ profile + PROC073D-RoundHoles-Plated.TXT

    Modelled in print orientation: plate flat on the bed, bosses and foot
    growing upwards, no support material needed. In use the part is rotated
    90 degrees about X so the plate stands vertical and the foot is the base.
*/

/* ============================ boards ============================ */

// ---- STM32F746G-DISCO ----
stm_w      = 80.00;
stm_h      = 130.00;
stm_holes  = [[4, 4], [76, 4], [4, 126], [76, 126]];
stm_hole_d = 3.4;               // M3 clearance, opened up for print shrink

// ---- MMWAVEICBOOST ----
icb_w      = 70.00;
icb_h      = 134.62;
// Exact drill positions relative to the board's lower-left corner. TI placed
// these slightly irregularly (up to 0.5 mm), so they are listed individually
// rather than averaged into a symmetric rectangle.
icb_holes  = [[3.37, 54.52], [60.27, 54.52], [3.45, 131.32], [60.07, 131.83]];
icb_hole_d = 3.4;               // M3 clearance; the PCB holes are 4.32 mm, so
                                // the carrier is a loose fit on M3 and wants a
                                // washer under each screw head
// The drill data is given with the ISK end at +Y, which is the way up we want:
// radar at the top, connectors and power jack at the bottom. Setting this true
// turns the carrier over, moving the bosses and windows to suit.
icb_flip   = false;

// ---- xWR6843ISK, preview only ----
// The module hangs off the bottom end of the carrier, so the numbers that
// matter are how far it drops below the carrier's lower edge and how far in
// from the carrier's left edge it starts. Both are directly measurable; check
// isk_drop with a ruler, since a wrong value here is what would let the module
// foul the foot.
isk_w      = 55.00;
isk_h      = 68.46;
isk_drop   = 15.92;
isk_inset  = 8.62;
isk_lift   = 11.0;              // board-to-board connector stack height

/* ============================ layout ============================ */

// The Discovery is mounted LCD-forward, so its pin headers face the plate.
// The gap between the boards therefore carries slots for the jumper harness
// to cross from behind the plate to the radar side.
// With the radar at the top, the carrier's power jack ends up on its right-hand
// edge, so the carrier goes on the right of the assembly to leave that edge
// facing open air.
icb_left      = false;

board_gap     = 16;
margin_side   = 8;
margin_top    = 9;
margin_bottom = 14;             // keeps the boards clear of the foot

// With the radar overhanging the top rather than the bottom, nothing hangs down
// near the foot any more, so the two boards can sit level.
icb_rise      = 0;

plate_t       = 4;
// ST specifies 15 mm plastic spacers for the Discovery board, so the same
// height is used for both boards to keep them coplanar.
standoff_h    = 15;
boss_wall     = 1.8;
corner_r      = 6;

/* ========================== tripod foot ========================= */

foot_width = 90;
foot_t     = 10;                // base thickness in use
foot_depth = 45;                // how far the base reaches forward
tripod_d   = 7.0;               // 1/4"-20 clearance
nut_af     = 11.4;              // 1/4"-20 hex nut across flats, plus fit
nut_t      = 6.0;
nut_floor  = 3.0;               // material left under the nut, in compression
nut_rot    = 30;                // points a corner up, so the bore self-supports
tripod_out = 24;                // screw axis, measured out from the plate face

// Full-width rib stiffening the plate-to-foot joint. It replaces conventional
// gussets, which would have run into the underside of the boards.
rib_depth  = 24;                // height reached up the plate, in use
rib_clear  = 1.5;               // gap left in front of the rib to the PCBs

/* ========================== fastening ========================== */

// M3 throughout, so one screw and one nut fit every hole.
//
// Each pillar is bored right through, and the plate carries a hex pocket that
// runs its full thickness, open at the back. An ordinary M3 nut pushes in from
// behind and seats against the underside of the pillar, which is the shoulder
// that takes the load. The hex stops it turning, so the screw goes in from the
// board side with no spanner needed. Tightening also draws the nut up into its
// seat, so it cannot work loose even if it starts out sitting low.
//
// Running the pocket the full 4 mm rather than just the nut's thickness is what
// keeps the screw short: the nut ends up near the front face of the plate, so
// an M3 x 20 reaches it with the whole nut engaged and its tip still buried.
pcb_nut_af = 5.7;               // M3 nut, 5.5 across flats, plus fit

/* ======================= harness openings ====================== */

// Slots in the strip between the boards, so the jumpers can pass from the
// Discovery headers (behind the plate) to the radar headers (in front).
wire_slot_w    = 8;
wire_slot_spans = [[50, 25], [90, 25]];   // [y, height], plate coordinates

// Openings behind the PCBs, given as [x, y, w, h] in board coordinates.
// The defaults clear every mounting boss by roughly 5 mm; add entries here if
// a connector sits outside them.
stm_windows = [[12, 12, stm_w - 24, stm_h - 24]];
// Three overlapping rectangles that merge into one opening. The wide lobes sit
// clear of the carrier's two boss rows; the narrow waist squeezes between the
// middle pair, leaving a strip down each side of the board to carry them.
icb_windows = [[8, 12, 54, 34], [10, 44, 43, 20], [8, 62, 54, 62]];

/* ============================ preview =========================== */

show_boards = true;             // set false before exporting an STL
in_use      = false;            // true tips the part into its mounted pose

$fn = 72;

/* =========================== derived =========================== */

icb_x   = icb_left ? margin_side : margin_side + stm_w + board_gap;
stm_x   = icb_left ? margin_side + icb_w + board_gap : margin_side;
icb_y   = margin_bottom + icb_rise;
stm_y   = margin_bottom;
board_z = plate_t + standoff_h;

plate_w = margin_side * 2 + stm_w + board_gap + icb_w;
plate_h = max(stm_y + stm_h, icb_y + icb_h) + margin_top;

// Lower-left corner of the ISK module. It hangs off whichever end of the
// carrier is away from the connectors, so flipping the carrier moves it from
// overhanging the bottom to overhanging the top.
isk_x   = icb_flip ? icb_x + isk_inset
                   : icb_x + icb_w - isk_inset - isk_w;
isk_y   = icb_flip ? icb_y - isk_drop
                   : icb_y + icb_h + isk_drop - isk_h;

// If one column has to reach much higher than the other, the plate is stepped
// rather than rectangular, and step_x splits the two midway across the board
// gap. With the columns nearly level the step is dropped automatically.
gap_x   = margin_side + (icb_left ? icb_w : stm_w);
step_x  = gap_x + board_gap / 2;
step_y  = stm_y + stm_h + margin_top;
step_r  = 10;                   // fillet in the re-entrant corner
stepped = plate_h - step_y > 2 * step_r;

wire_slot_x = gap_x + (board_gap - wire_slot_w) / 2;

assert(isk_y > foot_t + 3,
       "ISK module would foul the tripod foot: raise icb_rise or margin_bottom");

rib_h   = board_z - rib_clear;
foot_x  = (plate_w - foot_width) / 2;

/* ======================= helper geometry ======================= */

// Point and rectangle mapping into the ICBOOST footprint, honouring icb_flip.
function icb_pt(p)   = icb_flip ? [icb_w - p[0], icb_h - p[1]] : p;
function icb_rect(c) = icb_flip
    ? [icb_w - c[0] - c[2], icb_h - c[1] - c[3], c[2], c[3]]
    : c;

module rrect(w, h, r) {
    hull()
        for (p = [[r, r], [w - r, r], [r, h - r], [w - r, h - r]])
            translate(p) circle(r = r);
}

// Lightening window, positioned by its lower-left corner.
module window(x, y, w, h, r = 5) {
    translate([x, y, -1])
        linear_extrude(plate_t + 2)
            rrect(w, h, r);
}

// Material added back into a re-entrant corner, occupying the quadrant that
// runs up in +Y and left in -X from the origin.
module inner_fillet(r) {
    difference() {
        translate([-r, 0]) square(r);
        translate([-r, r]) circle(r = r);
    }
}

module plate_outline() {
    if (!stepped) {
        rrect(plate_w, plate_h, corner_r);
    } else union() {
        rrect(plate_w, step_y, corner_r);
        if (icb_left) rrect(step_x, plate_h, corner_r);
        else translate([step_x, 0]) rrect(plate_w - step_x, plate_h, corner_r);

        translate([step_x, step_y]) {
            if (icb_left) mirror([1, 0]) inner_fillet(step_r);
            else inner_fillet(step_r);
        }
    }
}

/* ====================== positive geometry ====================== */

module plate_slab() {
    linear_extrude(plate_t) plate_outline();
}

module boss_bodies() {
    for (p = stm_holes)
        translate([stm_x + p[0], stm_y + p[1], 0])
            cylinder(d = stm_hole_d + 2 * boss_wall, h = board_z);
    for (p = [for (q = icb_holes) icb_pt(q)])
        translate([icb_x + p[0], icb_y + p[1], 0])
            cylinder(d = icb_hole_d + 2 * boss_wall, h = board_z);
}

module foot_body() {
    translate([foot_x, 0, 0]) cube([foot_width, foot_t, foot_depth]);
}

module rib_body() {
    intersection() {
        linear_extrude(rib_h) plate_outline();
        translate([-1, 0, 0]) cube([plate_w + 2, rib_depth, rib_h]);
    }
}

/* ====================== negative geometry ====================== */

module lightening_windows() {
    for (c = stm_windows) window(stm_x + c[0], stm_y + c[1], c[2], c[3]);
    for (c = [for (w = icb_windows) icb_rect(w)])
        window(icb_x + c[0], icb_y + c[1], c[2], c[3]);
}

module harness_slots() {
    for (s = wire_slot_spans)
        window(wire_slot_x, s[0], wire_slot_w, s[1], wire_slot_w / 2);
}

module screw_holes() {
    for (p = stm_holes)
        translate([stm_x + p[0], stm_y + p[1], -1])
            cylinder(d = stm_hole_d, h = board_z + 2);
    for (p = [for (q = icb_holes) icb_pt(q)])
        translate([icb_x + p[0], icb_y + p[1], -1])
            cylinder(d = icb_hole_d, h = board_z + 2);
}

// Hex pockets, opening at the back of the plate. They print as a hole in the
// first layers with a short bridge closing over them, so no support is needed.
module nut_traps() {
    for (p = concat([for (q = stm_holes) [stm_x + q[0], stm_y + q[1]]],
                    [for (q = icb_holes) let (r = icb_pt(q))
                        [icb_x + r[0], icb_y + r[1]]]))
        translate([p[0], p[1], -1])
            cylinder(d = pcb_nut_af / cos(30), h = plate_t + 1, $fn = 6);
}

module tripod_cuts() {
    // screw clearance, straight through the foot
    translate([plate_w / 2, -1, tripod_out])
        rotate([-90, 0, 0])
            cylinder(d = tripod_d, h = foot_t + 2);

    // Captive nut pocket. It has to open upwards in use and sit on a floor:
    // tightening drives the nut down onto that floor, which then bears on the
    // tripod head. A pocket opening the other way would clamp nothing.
    translate([plate_w / 2, nut_floor, tripod_out])
        rotate([-90, 0, 0])
            rotate([0, 0, nut_rot])
                cylinder(d = nut_af / cos(30), h = foot_t - nut_floor + 1,
                         $fn = 6);
}

/* ============================= part ============================= */

module support() {
    difference() {
        union() {
            plate_slab();
            rib_body();
            foot_body();
            boss_bodies();
        }
        lightening_windows();
        harness_slots();
        screw_holes();
        nut_traps();
        tripod_cuts();
    }
}

/* ============================ preview =========================== */

module board_preview() {
    color([0.15, 0.45, 0.20, 0.35]) {
        translate([stm_x, stm_y, board_z]) cube([stm_w, stm_h, 1.6]);
        translate([icb_x, icb_y, board_z]) cube([icb_w, icb_h, 1.6]);
    }
    color([0.85, 0.45, 0.10, 0.35])
        translate([isk_x, isk_y, board_z + 1.6 + isk_lift])
            cube([isk_w, isk_h, 1.6]);
}

rotate(in_use ? [90, 0, 0] : [0, 0, 0]) {
    support();
    if (show_boards) board_preview();
}
