"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (NoAction clip builder)
2026-11-29

Cut YouTube workout videos into UCF101-style NoAction clips.

Each row of the manifest CSV is one clip: group, source, start, end.
A group can hold clips from several source videos, but one source video
can only belong to one group, so no video leaks across splits. Clips
are saved as 320x240, 25 fps .avi files named
v_NoAction_gXX_cYY.avi so the existing notebooks treat them like any
other UCF101 class. Groups 1-7 go to the test list, 8-25 to the train
list (the notebook splits 22-25 off for validation).

Usage (from the repo root):
    pip install yt-dlp
    python SCRIPTS/make_noaction_clips.py --manifest my_clips.csv
"""

import argparse
import csv
import glob
import os
import subprocess
import sys
from urllib.parse import parse_qs, urlparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, 'DATA')
CLASS_NAME = 'NoAction'
MIN_SECONDS = 2
MAX_SECONDS = 12


# Define function to convert a timestamp to seconds
def to_seconds(timestamp):
    """
    Convert a timestamp written as ss, mm:ss or hh:mm:ss to seconds

    Parameters:
        timestamp (string)

    Returns:
        number of seconds (float)
    """
    # Split the timestamp into its parts
    parts = [float(part) for part in timestamp.strip().split(':')]

    # Add up the parts from hours down to seconds
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + part

    return seconds


# Define function to read and check the manifest
def read_manifest(manifest_path):
    """
    Read the manifest CSV and check groups, sources and clip lengths

    Parameters:
        manifest_path (string path to CSV)

    Returns:
        list of clip dictionaries with group, source, start, end
    """
    # Read every row of the CSV
    with open(manifest_path, newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))

    clips = []
    source_groups = {}

    # Check each row and convert its values
    for line_number, row in enumerate(rows, start=2):
        group = int(row['group'])
        source = row['source'].strip()
        start = to_seconds(row['start'])
        end = to_seconds(row['end'])

        # Stop if the group number is outside UCF101's 1-25 range
        if not 1 <= group <= 25:
            sys.exit(f'Line {line_number}: group must be 1-25, got {group}')

        # Stop if a source video is used in more than one group
        source_key = video_id(source) if source.startswith('http') else source
        if source_groups.setdefault(source_key, group) != group:
            sys.exit(f'Line {line_number}: {source} is already in group '
                     f'{source_groups[source_key]}. One group per video.')

        # Warn if the clip is much shorter or longer than UCF101 clips
        length = end - start
        if not MIN_SECONDS <= length <= MAX_SECONDS:
            print(f'Warning line {line_number}: clip is {length:.1f} s '
                  f'(aim for {MIN_SECONDS}-{MAX_SECONDS} s)')

        clips.append({'group': group, 'source': source,
                      'start': start, 'end': end})

    return clips


# Define function to get the video ID from a YouTube link
def video_id(url):
    """
    Get the YouTube video ID from a watch, shorts or youtu.be link

    Parameters:
        url (string YouTube link)

    Returns:
        video ID (string)
    """
    # Read the ID from the v= part of a watch link
    parsed = urlparse(url)
    query_id = parse_qs(parsed.query).get('v')
    if query_id:
        return query_id[0]

    # Otherwise the ID is the last part of the path
    return parsed.path.rstrip('/').split('/')[-1]


# Define function to download one source video
def download_video(url, raw_dir):
    """
    Download a YouTube video once with yt-dlp, named after its video ID

    Parameters:
        url (string YouTube link)
        raw_dir (string folder for downloads)

    Returns:
        path to the downloaded video (string)
    """
    # Reuse the video if it was already downloaded
    name = video_id(url)
    existing = glob.glob(os.path.join(raw_dir, f'{name}.*'))
    if existing:
        return existing[0]

    # Download video only, at 480p or lower, named by its ID
    os.makedirs(raw_dir, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'yt_dlp',
                    '-f', 'bv*[height<=480]/b[height<=480]/b',
                    '-o', os.path.join(raw_dir, f'{name}.%(ext)s'),
                    url], check=True)

    return glob.glob(os.path.join(raw_dir, f'{name}.*'))[0]


# Define function to cut one clip in UCF101 format
def cut_clip(video_path, start, end, clip_path):
    """
    Cut a clip, crop it to 4:3 and save it as 320x240, 25 fps, no audio

    Parameters:
        video_path (string path to source video)
        start (float seconds)
        end (float seconds)
        clip_path (string path for the .avi clip)

    Returns:
        None
    """
    # Crop the centre to 4:3 so frames match UCF101's shape
    video_filter = ("crop='min(iw,ih*4/3)':'min(ih,iw*3/4)',"
                    'scale=320:240,setsar=1')

    # Run ffmpeg to cut, crop, resize and re-encode the clip
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error',
                    '-ss', str(start), '-i', video_path,
                    '-t', str(end - start), '-an',
                    '-vf', video_filter, '-r', '25',
                    '-c:v', 'mpeg4', '-q:v', '4', clip_path], check=True)


# Define function to write the NoAction train and test lists
def write_split_lists(clip_dir, list_dir):
    """
    Write UCF101-style train and test lists for every clip in clip_dir

    Parameters:
        clip_dir (string folder holding NoAction clips)
        list_dir (string ucfTrainTestlist folder)

    Returns:
        number of train clips, number of test clips
    """
    train_lines, test_lines = [], []

    # Sort every clip into test (groups 1-7) or train (groups 8-25)
    for clip_path in sorted(glob.glob(os.path.join(clip_dir, '*.avi'))):
        clip_name = os.path.basename(clip_path)
        group = int(clip_name.split('_g')[1][:2])
        line = f'{CLASS_NAME}/{clip_name}\n'

        if group <= 7:
            test_lines.append(line)
        else:
            train_lines.append(line)

    # Save both lists next to the official UCF101 lists
    os.makedirs(list_dir, exist_ok=True)
    with open(os.path.join(list_dir, 'noaction_trainlist01.txt'), 'w') as file:
        file.writelines(train_lines)
    with open(os.path.join(list_dir, 'noaction_testlist01.txt'), 'w') as file:
        file.writelines(test_lines)

    return len(train_lines), len(test_lines)


# Define function to run the whole build from the command line
def main():
    """
    Read the manifest, download sources, cut clips and write split lists

    Parameters:
        none (reads command-line arguments)

    Returns:
        None
    """
    # Read the command-line arguments
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[1])
    parser.add_argument('--manifest', required=True,
                        help='CSV with columns group,source,start,end')
    parser.add_argument('--out', default=os.path.join(
        DATA_DIR, 'UCF-101', CLASS_NAME), help='folder for the clips')
    parser.add_argument('--raw', default=os.path.join(DATA_DIR, 'noaction_raw'),
                        help='folder for downloaded source videos')
    parser.add_argument('--lists', default=os.path.join(
        DATA_DIR, 'ucfTrainTestlist'), help='folder for the split lists')
    args = parser.parse_args()

    # Check the manifest before downloading anything
    clips = read_manifest(args.manifest)
    os.makedirs(args.out, exist_ok=True)
    clip_counts = {}

    # Delete old clips of these groups so leftover clip numbers don't stay
    for group in {clip['group'] for clip in clips}:
        pattern = f'v_{CLASS_NAME}_g{group:02d}_c*.avi'
        for old_path in glob.glob(os.path.join(args.out, pattern)):
            os.remove(old_path)

    # Download each source once and cut its clips in manifest order
    for clip in clips:
        group = clip['group']
        source = clip['source']

        if source.startswith('http'):
            video_path = download_video(source, args.raw)
        else:
            video_path = source

        # Number clips within each group: c01, c02, ...
        clip_counts[group] = clip_counts.get(group, 0) + 1
        clip_name = f'v_{CLASS_NAME}_g{group:02d}_c{clip_counts[group]:02d}.avi'

        cut_clip(video_path, clip['start'], clip['end'],
                 os.path.join(args.out, clip_name))
        print(f'Saved {clip_name}')

    # Rebuild the split lists from every clip now in the folder
    n_train, n_test = write_split_lists(args.out, args.lists)
    print(f'{len(clips)} clips cut. Lists now hold '
          f'{n_train} train and {n_test} test clips.')


if __name__ == '__main__':
    main()
