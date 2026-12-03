
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="South Korea Comeback Intelligence", page_icon="🎵", layout="wide")

REQUIRED_COLUMNS = [
    "date", "position", "song", "artist", "popularity", "duration_ms",
    "album_type", "total_tracks", "is_explicit", "album_cover_url"
]

@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        raw = pd.read_csv(uploaded_file)
    else:
        candidates = [
            Path("Atlantic_South_Korea.csv"),
            Path(__file__).with_name("Atlantic_South_Korea.csv")
        ]
        data_file = next((p for p in candidates if p.exists()), None)
        if data_file is None:
            return None, 0
        raw = pd.read_csv(data_file)
    missing = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    df = raw[REQUIRED_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    for col in ["position", "popularity", "duration_ms", "total_tracks"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["song"] = df["song"].astype("string").str.strip()
    df["artist"] = df["artist"].astype("string").str.strip()
    df["album_type"] = df["album_type"].astype("string").str.strip().str.lower()
    df["is_explicit"] = df["is_explicit"].astype(str).str.lower().map(
        {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    )
    df["duration_min"] = df["duration_ms"] / 60000
    df["song_artist_id"] = df["song"].fillna("").str.casefold() + " | " + df["artist"].fillna("").str.casefold()
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    df = df.dropna(subset=["date", "position", "popularity", "song", "artist", "album_type", "is_explicit"])
    df["position"] = df["position"].astype(int)
    df = df.sort_values(["song_artist_id", "date", "position"])
    return df, removed

def make_events(df):
    observed_dates = pd.Index(sorted(df["date"].dropna().unique()))
    date_to_idx = {date: i for i, date in enumerate(observed_dates)}
    d = df.drop_duplicates(["song_artist_id", "date"]).copy()
    d["_idx"] = d["date"].map(date_to_idx)
    d = d.sort_values(["song_artist_id", "date"])
    prev_idx = d.groupby("song_artist_id")["_idx"].shift()
    d["_new"] = prev_idx.isna() | ((d["_idx"] - prev_idx) > 1)
    d["stint_number"] = d.groupby("song_artist_id")["_new"].cumsum().astype(int)
    stints = d.groupby(["song_artist_id", "stint_number"], as_index=False).agg(
        song=("song", "first"), artist=("artist", "first"), album_type=("album_type", "first"),
        total_tracks=("total_tracks", "first"), is_explicit=("is_explicit", "first"),
        duration_min=("duration_min", "first"), entry_date=("date", "min"), exit_date=("date", "max"),
        days_retained=("date", "nunique"), rank_at_entry=("position", "first"), exit_rank=("position", "last"),
        exit_popularity=("popularity", "last"), best_rank=("position", "min"), popularity_at_entry=("popularity", "first"),
        mean_popularity=("popularity", "mean"), album_cover_url=("album_cover_url", "first")
    ).sort_values(["song_artist_id", "stint_number"])
    stints["event_type"] = np.where(stints["stint_number"].eq(1), "First entry", "Re-entry")
    stints["previous_exit_date"] = stints.groupby("song_artist_id")["exit_date"].shift()
    stints["previous_exit_rank"] = stints.groupby("song_artist_id")["exit_rank"].shift()
    stints["previous_exit_popularity"] = stints.groupby("song_artist_id")["exit_popularity"].shift()
    stints["gap_days"] = (stints["entry_date"] - stints["previous_exit_date"]).dt.days - 1
    stints["rank_jump"] = stints["previous_exit_rank"] - stints["rank_at_entry"]
    stints["rank_recovery_speed"] = stints["rank_jump"] / stints["gap_days"].clip(lower=1)
    stints["popularity_change"] = stints["popularity_at_entry"] - stints["previous_exit_popularity"]

    daily = d.groupby(["song_artist_id", "date"], as_index=False).agg(position=("position", "min"), popularity=("popularity", "mean"))
    extra = []
    for _, e in stints.iterrows():
        sub = daily[(daily["song_artist_id"] == e["song_artist_id"]) &
                    (daily["date"] >= e["entry_date"]) &
                    (daily["date"] <= min(e["exit_date"], e["entry_date"] + pd.Timedelta(days=6)))].sort_values("date")
        if sub.empty:
            continue
        peak = sub.loc[sub["position"].idxmin()]
        post = sub[sub["date"] >= peak["date"]]
        decay = 0.0
        if len(post) > 1 and post["date"].nunique() > 1:
            x = (post["date"] - post["date"].min()).dt.days.to_numpy()
            decay = float(np.polyfit(x, post["position"].to_numpy(), 1)[0])
        extra.append({"song_artist_id": e["song_artist_id"], "stint_number": e["stint_number"],
                      "peak_rank_7d": int(peak["position"]), "peak_date_7d": peak["date"],
                      "rank_decay_per_day": decay})
    stints = stints.merge(pd.DataFrame(extra), on=["song_artist_id", "stint_number"], how="left")
    mask = stints["event_type"].eq("Re-entry")
    stints["momentum_spike_score"] = np.nan
    if mask.any():
        r, p = stints.loc[mask, "rank_jump"].fillna(0), stints.loc[mask, "popularity_change"].fillna(0)
        def scale(s):
            return (s - s.min()) / (s.max() - s.min()) * 100 if s.max() != s.min() else pd.Series(50.0, index=s.index)
        stints.loc[mask, "momentum_spike_score"] = 0.5 * scale(r) + 0.5 * scale(p)
    return stints

def make_leaderboard(events):
    summary = events.groupby("song_artist_id", as_index=False).agg(
        song=("song", "first"), artist=("artist", "first"), album_type=("album_type", "first"),
        total_tracks=("total_tracks", "first"), is_explicit=("is_explicit", "first"),
        duration_min=("duration_min", "first"), reentry_count=("event_type", lambda x: int((x == "Re-entry").sum())),
        average_retention_days=("days_retained", "mean"), best_rank=("best_rank", "min"),
        average_momentum_score=("momentum_spike_score", "mean"), average_popularity=("mean_popularity", "mean")
    )
    summary["fandom_intensity_proxy"] = (
        0.45 * summary["reentry_count"].rank(pct=True) * 100 +
        0.35 * summary["average_momentum_score"].fillna(0).rank(pct=True) * 100 +
        0.20 * summary["average_retention_days"].rank(pct=True) * 100
    )
    return summary.sort_values("fandom_intensity_proxy", ascending=False)

st.title("🎵 South Korea Top 50 | Comeback Intelligence")
st.caption("Chart re-entry • comeback momentum • retention • fandom-intensity proxy")
st.markdown("This dashboard analyses playlist behaviour. Re-entry and momentum are **proxies**; they do not prove that fandom activity caused a chart return.")

with st.sidebar:
    st.header("Data & filters")
    uploaded = st.file_uploader("Upload playlist CSV (optional)", type=["csv"])
    try:
        base_df, duplicates_removed = load_data(uploaded)
    except Exception as exc:
        st.error(str(exc))
        st.stop()
    if base_df is None:
        st.warning("Place Atlantic_South_Korea.csv beside streamlit_app.py or upload it above.")
        st.stop()
    st.caption(f"{len(base_df):,} clean rows • {duplicates_removed:,} exact duplicates removed")
    min_date, max_date = base_df["date"].min().date(), base_df["date"].max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    artists = ["All"] + sorted(base_df["artist"].dropna().unique().tolist())
    selected_artist = st.selectbox("Artist", artists)
    songs = ["All"] + sorted(base_df["song"].dropna().unique().tolist())
    selected_song = st.selectbox("Song", songs)
    min_reentries = st.slider("Minimum re-entry count", 0, 10, 0)
    album_types = sorted(base_df["album_type"].dropna().unique().tolist())
    selected_types = st.multiselect("Album type", album_types, default=album_types)
    content_filter = st.radio("Explicit content", ["All", "Clean", "Explicit"], horizontal=False)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    start_date, end_date = pd.Timestamp(min_date), pd.Timestamp(max_date)

# Apply categorical filters to the full history first so a date-range filter does not
# accidentally relabel a returning song as a first-time chart entry.
history = base_df.copy()
if selected_artist != "All":
    history = history[history["artist"] == selected_artist]
if selected_song != "All":
    history = history[history["song"] == selected_song]
if selected_types:
    history = history[history["album_type"].isin(selected_types)]
if content_filter == "Clean":
    history = history[~history["is_explicit"]]
elif content_filter == "Explicit":
    history = history[history["is_explicit"]]

filtered = history[(history["date"] >= start_date) & (history["date"] <= end_date + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))].copy()
all_events = make_events(history) if not history.empty else pd.DataFrame()
events = all_events[(all_events["entry_date"] >= start_date) & (all_events["entry_date"] <= end_date)] if not all_events.empty else pd.DataFrame()
if events.empty:
    st.warning("No chart entry or re-entry events match the selected filters and date range.")
    st.stop()
leaderboard = make_leaderboard(events)
reentries = events[events["event_type"] == "Re-entry"].copy()
songs_with_reentry = int((leaderboard["reentry_count"] > 0).sum())

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Playlist records", f"{len(filtered):,}")
c2.metric("Songs", f"{filtered['song_artist_id'].nunique():,}")
c3.metric("Re-entry events", f"{len(reentries):,}")
c4.metric("Songs with re-entry", f"{songs_with_reentry:,}")
c5.metric("Avg. comeback score", f"{reentries['momentum_spike_score'].mean():.1f}" if not reentries.empty else "—")
album_mean = reentries.loc[reentries["album_type"] == "album", "momentum_spike_score"].mean()
single_mean = reentries.loc[reentries["album_type"] == "single", "momentum_spike_score"].mean()
album_advantage = album_mean - single_mean if pd.notna(album_mean) and pd.notna(single_mean) else np.nan
c6.metric("Album advantage index", f"{album_advantage:+.1f}" if pd.notna(album_advantage) else "—")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Re-entry timeline", "Momentum & sustainability", "First entry vs comeback",
    "Content attributes", "Fandom leaderboard"
])

with tab1:
    st.subheader("Re-entry timeline")
    if reentries.empty:
        st.info("No re-entry events were detected for the current filters.")
    else:
        timeline = reentries.copy()
        timeline["label"] = timeline["song"] + " — " + timeline["artist"]
        fig = px.scatter(timeline, x="entry_date", y="label", size="momentum_spike_score",
                         color="album_type", hover_data=["gap_days", "rank_at_entry", "previous_exit_rank",
                         "rank_jump", "popularity_change", "days_retained"],
                         title="Song re-entries over time")
        st.plotly_chart(fig, use_container_width=True)
        monthly = reentries.assign(month=reentries["entry_date"].dt.to_period("M").dt.to_timestamp()).groupby("month").size().reset_index(name="reentries")
        st.plotly_chart(px.bar(monthly, x="month", y="reentries", title="Monthly re-entry volume"), use_container_width=True)

with tab2:
    st.subheader("Comeback momentum and post-entry sustainability")
    if reentries.empty:
        st.info("No re-entry events available.")
    else:
        left, right = st.columns(2)
        left.plotly_chart(px.scatter(reentries, x="rank_jump", y="popularity_change", color="album_type",
                                     size="days_retained", hover_name="song",
                                     title="Rank improvement vs popularity change"), use_container_width=True)
        right.plotly_chart(px.scatter(reentries, x="momentum_spike_score", y="days_retained",
                                      color="album_type", hover_name="song",
                                      title="Momentum score vs chart retention"), use_container_width=True)
        st.plotly_chart(px.histogram(reentries, x="rank_decay_per_day", color="album_type",
                                     title="Post-peak rank decay slope (positive = worsening rank)"),
                        use_container_width=True)
        st.dataframe(reentries[["song", "artist", "entry_date", "gap_days", "rank_jump", "rank_recovery_speed",
                                "popularity_change", "peak_rank_7d", "days_retained",
                                "rank_decay_per_day", "momentum_spike_score"]]
                     .sort_values("momentum_spike_score", ascending=False), use_container_width=True)

with tab3:
    st.subheader("First entry vs subsequent re-entry")
    comparison = events.groupby("event_type").agg(
        events=("song", "size"), average_entry_rank=("rank_at_entry", "mean"),
        average_retention_days=("days_retained", "mean"),
        average_popularity=("popularity_at_entry", "mean"),
        average_best_rank=("best_rank", "mean")
    ).reset_index()
    st.dataframe(comparison.round(2), use_container_width=True)
    plot_data = events.copy()
    plot_data["rank_group"] = plot_data["event_type"]
    st.plotly_chart(px.box(plot_data, x="rank_group", y="days_retained", color="rank_group",
                           title="Chart-stint retention: first entry vs re-entry"), use_container_width=True)
    st.plotly_chart(px.box(plot_data, x="rank_group", y="rank_at_entry", color="rank_group",
                           title="Entry position: first entry vs re-entry"), use_container_width=True)

with tab4:
    st.subheader("Content attributes vs comeback momentum")
    if reentries.empty:
        st.info("No re-entry events available for attribute comparisons.")
    else:
        a, b = st.columns(2)
        album_stats = reentries.groupby("album_type", as_index=False).agg(
            events=("song", "size"), mean_momentum=("momentum_spike_score", "mean"),
            median_retention=("days_retained", "median"), mean_rank_jump=("rank_jump", "mean")
        )
        explicit_stats = reentries.groupby("is_explicit", as_index=False).agg(
            events=("song", "size"), mean_momentum=("momentum_spike_score", "mean"),
            median_retention=("days_retained", "median")
        )
        a.plotly_chart(px.bar(album_stats, x="album_type", y="mean_momentum", color="album_type",
                              title="Average comeback momentum by album type"), use_container_width=True)
        b.plotly_chart(px.bar(explicit_stats, x="is_explicit", y="mean_momentum", color="is_explicit",
                              title="Average comeback momentum: explicit vs clean"), use_container_width=True)
        st.plotly_chart(px.scatter(reentries, x="total_tracks", y="momentum_spike_score",
                                   color="album_type", size="days_retained", hover_name="song",
                                   title="Album size vs comeback momentum"), use_container_width=True)
        st.plotly_chart(px.scatter(reentries, x="duration_min", y="momentum_spike_score",
                                   color="is_explicit", hover_name="song",
                                   title="Song duration vs comeback momentum"), use_container_width=True)
        st.caption("Interpret group differences descriptively. Small or imbalanced groups may not support reliable conclusions.")

with tab5:
    st.subheader("Fandom intensity proxy leaderboard")
    board = leaderboard[leaderboard["reentry_count"] >= min_reentries].copy()
    st.caption("Score weights: re-entry frequency 45%, average momentum 35%, average retention 20%. Percentile-based and relative to the filtered dataset.")
    st.plotly_chart(px.bar(board.head(20).sort_values("fandom_intensity_proxy"),
                           x="fandom_intensity_proxy", y="song", color="album_type",
                           hover_data=["artist", "reentry_count", "average_momentum_score",
                                       "average_retention_days", "best_rank"],
                           orientation="h", title="Top songs by fandom-intensity proxy"),
                    use_container_width=True)
    st.dataframe(board[["song", "artist", "reentry_count", "average_momentum_score",
                        "average_retention_days", "fandom_intensity_proxy", "best_rank"]]
                 .sort_values("fandom_intensity_proxy", ascending=False), use_container_width=True)

st.divider()
st.subheader("Data quality")
daily = filtered.groupby("date").size().rename("rows").reset_index()
q1, q2, q3 = st.columns(3)
q1.metric("Dates in filtered data", f"{len(daily):,}")
q2.metric("Dates with exactly 50 rows", f"{int((daily['rows'] == 50).sum()):,}")
q3.metric("Dates with other row counts", f"{int((daily['rows'] != 50).sum()):,}")
with st.expander("View daily row-count exceptions"):
    st.dataframe(daily[daily["rows"] != 50], use_container_width=True)

csv_events = events.to_csv(index=False).encode("utf-8")
csv_board = leaderboard.to_csv(index=False).encode("utf-8")
d1, d2 = st.columns(2)
d1.download_button("Download chart events CSV", csv_events, "chart_comeback_events.csv", "text/csv")
d2.download_button("Download fandom leaderboard CSV", csv_board, "fandom_intensity_leaderboard.csv", "text/csv")

st.caption("Method note: re-entry is defined from consecutive observed playlist dates. Popularity is the supplied API score, not stream volume. Fandom intensity is a proxy, not direct fan measurement or proof of causality.")
