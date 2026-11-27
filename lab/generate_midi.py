"""Генератор MIDI файлов для темы Рамо "Дикари" (Les Sauvages) в хип-хоп / рэп аранжировке."""
import struct
from pathlib import Path

def create_midi(tracks, bpm=140, ticks_per_beat=480):
    """
    tracks: list of lists of events:
      each event: ('note_on', tick, channel, note, velocity) or ('note_off', tick, channel, note)
    """
    out = bytearray()
    # Header: MThd, length=6, format=1 (multi-track), num_tracks, ticks_per_beat
    out += b"MThd"
    out += struct.pack(">IHHH", 6, 1, len(tracks), ticks_per_beat)

    tempo_us = int(60_000_000 / bpm)

    for i, track_events in enumerate(tracks):
        trk = bytearray()
        # Tempo event on first track at tick 0
        events_with_time = []
        if i == 0:
            # Set tempo
            events_with_time.append((0, bytearray([0xFF, 0x51, 0x03, (tempo_us >> 16) & 0xFF, (tempo_us >> 8) & 0xFF, tempo_us & 0xFF])))
        
        for ev in track_events:
            ev_type = ev[0]
            tick = ev[1]
            if ev_type == 'note_on':
                ch, note, vel = ev[2], ev[3], ev[4]
                events_with_time.append((tick, bytearray([0x90 | (ch & 0x0F), note & 0x7F, vel & 0x7F])))
            elif ev_type == 'note_off':
                ch, note = ev[2], ev[3]
                events_with_time.append((tick, bytearray([0x80 | (ch & 0x0F), note & 0x7F, 0])))

        # Sort by tick
        events_with_time.sort(key=lambda x: x[0])

        last_tick = 0
        for tick, ev_bytes in events_with_time:
            delta = tick - last_tick
            last_tick = tick
            # write variable length quantity
            vlq = []
            val = delta
            vlq.append(val & 0x7F)
            val >>= 7
            while val > 0:
                vlq.append((val & 0x7F) | 0x80)
                val >>= 7
            vlq.reverse()
            trk += bytes(vlq)
            trk += ev_bytes

        # End of track
        trk += bytes([0x00, 0xFF, 0x2F, 0x00])

        out += b"MTrk"
        out += struct.pack(">I", len(trk))
        out += trk

    return bytes(out)

def build_rameau_score():
    # 140 BPM, ticks_per_beat = 480
    # 1 beat = 480 ticks
    # 8th note = 240 ticks
    # 16th note = 120 ticks
    # 1 bar = 1920 ticks
    
    tpq = 480
    cello_events = []
    bass_events = []

    # Cello melody: Rameau - Les Sauvages (G minor)
    # Section A (2 times): 4 bars each = 8 bars
    # Section B (2 times): 4 bars each = 8 bars
    # Total = 16 bars (approx 27.4 seconds at 140 BPM)

    def add_note(events, start_tick, dur_ticks, note, vel=100, ch=0):
        events.append(('note_on', start_tick, ch, note, vel))
        events.append(('note_off', start_tick + dur_ticks, ch, note))

    # Notes in Cello range (G3=55, A3=57, Bb3=58, C4=60, D4=62, Eb4=63, F4=65, F#3=54)
    # Part A phrase (4 bars):
    # Bar 1: G3(8th), Bb3(8th), D4(8th), D4(8th), C4(16th), Bb3(16th), A3(8th), G3(quarter)
    # Bar 2: F#3(8th), A3(8th), C4(8th), C4(8th), Bb3(16th), A3(16th), G3(8th), F#3(quarter)
    # Bar 3: G3(8th), Bb3(8th), D4(8th), D4(8th), C4(16th), Bb3(16th), A3(8th), G3(quarter)
    # Bar 4: A3(8th), D3(8th), F#3(8th), A3(8th), G3(half)

    def render_part_a(bar_offset):
        b = bar_offset * 1920
        # Bar 1
        add_note(cello_events, b + 0, 200, 55, 110)    # G3
        add_note(cello_events, b + 240, 200, 58, 105)  # Bb3
        add_note(cello_events, b + 480, 200, 62, 115)  # D4
        add_note(cello_events, b + 720, 200, 62, 110)  # D4
        add_note(cello_events, b + 960, 105, 60, 105)  # C4
        add_note(cello_events, b + 1080, 105, 58, 100) # Bb3
        add_note(cello_events, b + 1200, 200, 57, 105) # A3
        add_note(cello_events, b + 1440, 420, 55, 115) # G3

        # Bar 2
        b2 = b + 1920
        add_note(cello_events, b2 + 0, 200, 54, 108)   # F#3
        add_note(cello_events, b2 + 240, 200, 57, 105) # A3
        add_note(cello_events, b2 + 480, 200, 60, 112) # C4
        add_note(cello_events, b2 + 720, 200, 60, 110) # C4
        add_note(cello_events, b2 + 960, 105, 58, 105) # Bb3
        add_note(cello_events, b2 + 1080, 105, 57, 100)# A3
        add_note(cello_events, b2 + 1200, 200, 55, 105)# G3
        add_note(cello_events, b2 + 1440, 420, 54, 112)# F#3

        # Bar 3
        b3 = b2 + 1920
        add_note(cello_events, b3 + 0, 200, 55, 110)
        add_note(cello_events, b3 + 240, 200, 58, 105)
        add_note(cello_events, b3 + 480, 200, 62, 115)
        add_note(cello_events, b3 + 720, 200, 62, 110)
        add_note(cello_events, b3 + 960, 105, 60, 105)
        add_note(cello_events, b3 + 1080, 105, 58, 100)
        add_note(cello_events, b3 + 1200, 200, 57, 105)
        add_note(cello_events, b3 + 1440, 420, 55, 115)

        # Bar 4
        b4 = b3 + 1920
        add_note(cello_events, b4 + 0, 200, 57, 110)   # A3
        add_note(cello_events, b4 + 240, 200, 50, 105)  # D3
        add_note(cello_events, b4 + 480, 200, 54, 110)  # F#3
        add_note(cello_events, b4 + 720, 200, 57, 115)  # A3
        add_note(cello_events, b4 + 960, 900, 55, 120)  # G3

    def render_part_b(bar_offset):
        b = bar_offset * 1920
        # Bar 5
        add_note(cello_events, b + 0, 200, 58, 112)    # Bb3
        add_note(cello_events, b + 240, 200, 62, 110)  # D4
        add_note(cello_events, b + 480, 200, 65, 118)  # F4
        add_note(cello_events, b + 720, 200, 65, 115)  # F4
        add_note(cello_events, b + 960, 105, 63, 110)  # Eb4
        add_note(cello_events, b + 1080, 105, 62, 105) # D4
        add_note(cello_events, b + 1200, 200, 60, 105) # C4
        add_note(cello_events, b + 1440, 420, 58, 112) # Bb3

        # Bar 6
        b2 = b + 1920
        add_note(cello_events, b2 + 0, 200, 57, 110)   # A3
        add_note(cello_events, b2 + 240, 200, 60, 108) # C4
        add_note(cello_events, b2 + 480, 200, 63, 115) # Eb4
        add_note(cello_events, b2 + 720, 200, 63, 112) # Eb4
        add_note(cello_events, b2 + 960, 105, 62, 108) # D4
        add_note(cello_events, b2 + 1080, 105, 60, 102)# C4
        add_note(cello_events, b2 + 1200, 200, 58, 105)# Bb3
        add_note(cello_events, b2 + 1440, 420, 57, 112)# A3

        # Bar 7
        b3 = b2 + 1920
        add_note(cello_events, b3 + 0, 200, 55, 110)
        add_note(cello_events, b3 + 240, 200, 58, 105)
        add_note(cello_events, b3 + 480, 200, 62, 115)
        add_note(cello_events, b3 + 720, 200, 62, 110)
        add_note(cello_events, b3 + 960, 105, 60, 105)
        add_note(cello_events, b3 + 1080, 105, 58, 100)
        add_note(cello_events, b3 + 1200, 200, 57, 105)
        add_note(cello_events, b3 + 1440, 420, 55, 115)

        # Bar 8
        b4 = b3 + 1920
        add_note(cello_events, b4 + 0, 200, 54, 110)   # F#3
        add_note(cello_events, b4 + 240, 200, 55, 112) # G3
        add_note(cello_events, b4 + 480, 200, 57, 115) # A3
        add_note(cello_events, b4 + 720, 200, 50, 110) # D3
        add_note(cello_events, b4 + 960, 900, 55, 125) # G3

    # Bassline pattern (syncopated hip-hop 808-style contrabass)
    def render_bass_bar(bar_idx, root_note, fifth_note=None):
        b = bar_idx * 1920
        # Trap / hip-hop groove:
        # Hit on 1 (downbeat long), syncopated 2-and, 3, 4-and
        add_note(bass_events, b + 0, 420, root_note, 120, ch=1)
        add_note(bass_events, b + 720, 200, root_note, 105, ch=1)
        add_note(bass_events, b + 960, 400, root_note, 115, ch=1)
        f_note = fifth_note if fifth_note else root_note
        add_note(bass_events, b + 1680, 200, f_note, 110, ch=1)

    # 16 bars structure:
    # Bars 0..3: Part A
    # Bars 4..7: Part A (with double intensity)
    # Bars 8..11: Part B
    # Bars 12..15: Part B (with grand finale)
    render_part_a(0)
    render_part_a(4)
    render_part_b(8)
    render_part_b(12)

    # Bass roots (within 4-string contrabass range E1=28 .. G2=43):
    # A section: G1(31), D2(38), G1(31), D2(38)->G1(31)
    render_bass_bar(0, 31, 38)
    render_bass_bar(1, 38, 33)
    render_bass_bar(2, 31, 38)
    render_bass_bar(3, 38, 31)

    render_bass_bar(4, 31, 38)
    render_bass_bar(5, 38, 33)
    render_bass_bar(6, 31, 38)
    render_bass_bar(7, 38, 31)

    # B section: Bb1(34), F1(29), G1(31), D2(38)->G1(31)
    render_bass_bar(8, 34, 41)
    render_bass_bar(9, 29, 36)
    render_bass_bar(10, 31, 38)
    render_bass_bar(11, 38, 31)

    render_bass_bar(12, 34, 41)
    render_bass_bar(13, 29, 36)
    render_bass_bar(14, 31, 38)
    render_bass_bar(15, 38, 31)

    return cello_events, bass_events

def export_score_txt(events, bpm, out_file):
    """
    Преобразует список MIDI событий ('note_on' / 'note_off')
    в формат партитуры для render_score:
    start_sec dur_sec midi_note velocity
    """
    sec_per_tick = (60.0 / bpm) / 480.0
    active_notes = {} # note -> (start_tick, vel)
    score_lines = []

    # Sort events by tick
    sorted_events = sorted(events, key=lambda x: x[1])

    for ev in sorted_events:
        ev_type = ev[0]
        tick = ev[1]
        note = ev[3]
        if ev_type == 'note_on':
            vel = ev[4]
            if vel > 0:
                active_notes[note] = (tick, vel)
            else:
                if note in active_notes:
                    start_tick, start_vel = active_notes.pop(note)
                    dur_tick = tick - start_tick
                    score_lines.append((start_tick * sec_per_tick, dur_tick * sec_per_tick, note, start_vel))
        elif ev_type == 'note_off':
            if note in active_notes:
                start_tick, start_vel = active_notes.pop(note)
                dur_tick = tick - start_tick
                score_lines.append((start_tick * sec_per_tick, dur_tick * sec_per_tick, note, start_vel))

    score_lines.sort(key=lambda x: x[0])
    with open(out_file, "w", encoding="utf-8") as f:
        for start_s, dur_s, n, v in score_lines:
            f.write(f"{start_s:.4f} {dur_s:.4f} {n} {v:.1f}\n")
    print(f"Exported {len(score_lines)} notes to {out_file}")

if __name__ == "__main__":
    out_dir = Path("renders")
    out_dir.mkdir(exist_ok=True)
    
    cello_ev, bass_ev = build_rameau_score()
    
    # Save cello MIDI
    midi_cello = create_midi([cello_ev], bpm=140)
    (out_dir / "rameau_les_sauvages_cello.mid").write_bytes(midi_cello)
    print("Saved rameau_les_sauvages_cello.mid")

    # Save bass MIDI
    midi_bass = create_midi([bass_ev], bpm=140)
    (out_dir / "rameau_les_sauvages_bass.mid").write_bytes(midi_bass)
    print("Saved rameau_les_sauvages_bass.mid")

    # Save full combined multi-track MIDI
    midi_full = create_midi([cello_ev, bass_ev], bpm=140)
    (out_dir / "rameau_les_sauvages_full.mid").write_bytes(midi_full)
    print("Saved rameau_les_sauvages_full.mid")

    # Export score text files for render_score
    export_score_txt(cello_ev, bpm=140, out_file=out_dir / "cello_score.txt")
    export_score_txt(bass_ev, bpm=140, out_file=out_dir / "bass_score.txt")
