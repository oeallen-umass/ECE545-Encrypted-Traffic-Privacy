from pathlib import Path
from io import StringIO
import subprocess
import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent
capture_folder = project_root / "data" / "raw" / "own_captures"
output_folder = project_root / "data" / "processed"
output_folder.mkdir(exist_ok=True, parents=True)

tshark = Path(r"C:\Program Files\Wireshark\tshark.exe")
local_mac = input("Enter capture device MAC address: ").strip().lower()
window_size = 15

fields = [
    "frame.time_epoch",
    "frame.len",
    "eth.src",
    "eth.dst",
    "ip.src",
    "ip.dst",
    "ipv6.src",
    "ipv6.dst",
    "tcp.srcport",
    "tcp.dstport",
    "udp.srcport",
    "udp.dstport"
]


def load_packets(capture_file):
    # Extract TCP and UDP traffic involving the laptop
    display_filter = (
        f"eth.addr == {local_mac} && "
        "(ip || ipv6) && (tcp || udp)"
    )

    command = [
        str(tshark),
        "-n",
        "-r", str(capture_file),
        "-Y", display_filter,
        "-T", "fields",
        "-E", "header=y",
        "-E", "separator=,",
        "-E", "quote=d",
        "-E", "occurrence=f"
    ]

    for field in fields:
        command.extend(["-e", field])

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True
    )

    df = pd.read_csv(StringIO(result.stdout), low_memory=False)

    df = df.rename(columns={
        "frame.time_epoch": "timestamp",
        "frame.len": "packet_length"
    })

    # Combine IPv4 and IPv6 address fields
    df["src_ip"] = df["ip.src"].fillna(df["ipv6.src"])
    df["dst_ip"] = df["ip.dst"].fillna(df["ipv6.dst"])

    df["src_port"] = df["tcp.srcport"].fillna(df["udp.srcport"])
    df["dst_port"] = df["tcp.dstport"].fillna(df["udp.dstport"])

    df["protocol"] = np.where(
        df["tcp.srcport"].notna(), "TCP", "UDP"
    )

    for column in [
        "timestamp", "packet_length", "src_port", "dst_port"
    ]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=[
        "timestamp", "packet_length",
        "src_ip", "dst_ip", "src_port", "dst_port"
    ])

    return df.sort_values("timestamp").copy()


def get_flow_key(row):
    src = (str(row["src_ip"]), int(row["src_port"]))
    dst = (str(row["dst_ip"]), int(row["dst_port"]))

    endpoints = tuple(sorted([src, dst]))

    return (row["protocol"], endpoints)


def extract_features(df, activity, capture_name):
    if df.empty:
        return []

    df = df.copy()

    # Assign packets to fixed 15-second windows
    df["window"] = (
        (df["timestamp"] - df["timestamp"].min()) / window_size
    ).astype(int)

    df["flow_key"] = df.apply(get_flow_key, axis=1)

    results = []

    for (window, flow_key), group in df.groupby(
        ["window", "flow_key"]
    ):
        group = group.sort_values("timestamp")

        timestamps = group["timestamp"].to_numpy()
        lengths = group["packet_length"].to_numpy()

        duration = timestamps[-1] - timestamps[0]
        inter_arrival = np.diff(timestamps)

        # Determine direction using the local MAC address
        forward = group[group["eth.src"] == local_mac]
        backward = group[group["eth.dst"] == local_mac]

        forward_iat = np.diff(forward["timestamp"].to_numpy())
        backward_iat = np.diff(backward["timestamp"].to_numpy())

        results.append({
            "Capture": capture_name,
            "Activity": activity,
            "Window": window,
            "packet_count": len(group),
            "total_bytes": lengths.sum(),
            "duration": duration,
            "flowPktsPerSecond": len(group) / duration if duration > 0 else 0,
            "flowBytesPerSecond": lengths.sum() / duration if duration > 0 else 0,
            "min_flowiat": inter_arrival.min() if len(inter_arrival) else 0,
            "max_flowiat": inter_arrival.max() if len(inter_arrival) else 0,
            "mean_flowiat": inter_arrival.mean() if len(inter_arrival) else 0,
            "std_flowiat": inter_arrival.std() if len(inter_arrival) else 0,
            "total_fiat": forward_iat.sum() if len(forward_iat) else 0,
            "total_biat": backward_iat.sum() if len(backward_iat) else 0,
            "min_fiat": forward_iat.min() if len(forward_iat) else 0,
            "min_biat": backward_iat.min() if len(backward_iat) else 0,
            "max_fiat": forward_iat.max() if len(forward_iat) else 0,
            "max_biat": backward_iat.max() if len(backward_iat) else 0,
            "mean_fiat": forward_iat.mean() if len(forward_iat) else 0,
            "mean_biat": backward_iat.mean() if len(backward_iat) else 0
        })

    return results


capture_files = sorted(capture_folder.rglob("*.pcapng"))

if not capture_files:
    raise FileNotFoundError("No capture files found.")

all_results = []

for capture_file in capture_files:
    activity = capture_file.parent.name.upper()
    capture_name = capture_file.stem

    packets = load_packets(capture_file)
    flows = extract_features(packets, activity, capture_name)

    all_results.extend(flows)

    print(
        f"{capture_name:15s} | "
        f"Packets: {len(packets):6d} | "
        f"Flows: {len(flows):5d}"
    )

results_df = pd.DataFrame(all_results)

output_file = output_folder / "own_traffic_features.csv"
results_df.to_csv(output_file, index=False)

print(f"\nTotal flows: {len(results_df)}")

print("\nClass distribution:")
print(results_df["Activity"].value_counts())

print(f"\nSaved to: {output_file}")