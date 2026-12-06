"""
Main CLI entry point for BlunderRadar.
"""

import argparse

from blunder_radar.config import load_data_config
from blunder_radar.data.pipeline import read_dataset_as_dataframe, run_pipeline
from blunder_radar.data.quality_report import save_data_quality_report
from blunder_radar.features.pipeline import FeaturePipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="blunder-radar", description="BlunderRadar Chess Engine & Predictor CLI"
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Sub-commands")

    # Data subcommand
    data_parser = subparsers.add_parser("data", help="Data pipeline operations")
    data_sub = data_parser.add_subparsers(dest="data_action", help="Data actions")

    run_p = data_sub.add_parser("run", help="Run streaming data pipeline")
    run_p.add_argument(
        "--config", type=str, default="configs/data_config.yaml", help="Path to data config YAML"
    )
    run_p.add_argument("--source", type=str, default=None, help="PGN source (URL or file)")
    run_p.add_argument("--max-positions", type=int, default=None, help="Target positions")
    run_p.add_argument("--reset", action="store_true", help="Reset state and delete existing data")

    report_p = data_sub.add_parser(
        "report", help="Generate data quality report from existing parquet dataset"
    )
    report_p.add_argument(
        "--config", type=str, default="configs/data_config.yaml", help="Path to data config YAML"
    )

    # Features subcommand
    feat_parser = subparsers.add_parser("features", help="Feature engineering operations")
    feat_sub = feat_parser.add_subparsers(dest="feat_action", help="Feature actions")

    extract_p = feat_sub.add_parser("extract", help="Extract pre-move features from positions dataset")
    extract_p.add_argument(
        "--input",
        type=str,
        default="data/processed/positions.parquet",
        help="Path to input positions parquet",
    )
    extract_p.add_argument(
        "--output",
        type=str,
        default="data/processed/features.parquet",
        help="Path to output features parquet",
    )
    extract_p.add_argument(
        "--no-eval-before",
        action="store_true",
        help="Exclude pre-move engine evaluations from features",
    )
    extract_p.add_argument(
        "--workers", type=int, default=None, help="Number of parallel worker processes"
    )

    # Model subcommand
    model_parser = subparsers.add_parser("model", help="Model training operations")
    model_sub = model_parser.add_subparsers(dest="model_action", help="Model actions")
    train_p = model_sub.add_parser("train", help="Train, calibrate, compare and save models")
    train_p.add_argument("--config", type=str, default="configs/model_config.yaml")
    train_p.add_argument("--features", type=str, default=None, help="Features parquet path")
    train_p.add_argument("--trials", type=int, default=None, help="Optuna trials per model")
    train_p.add_argument("--quick", action="store_true", help="Fast smoke run (1 trial)")

    # Serve subcommand
    serve_parser = subparsers.add_parser("serve", help="Run the API or the dashboard")
    serve_sub = serve_parser.add_subparsers(dest="serve_action")
    api_p = serve_sub.add_parser("api", help="Run the FastAPI scoring service")
    api_p.add_argument("--host", default="0.0.0.0")  # noqa: S104
    api_p.add_argument("--port", type=int, default=8000)
    api_p.add_argument("--model", default=None, help="Model bundle path")
    dash_p = serve_sub.add_parser("dashboard", help="Run the Streamlit dashboard")
    dash_p.add_argument("--port", type=int, default=8501)
    dash_p.add_argument("--model", default=None, help="Model bundle path")

    # Stream subcommand
    stream_parser = subparsers.add_parser("stream", help="Real-time scoring pipeline")
    stream_sub = stream_parser.add_subparsers(dest="stream_action")
    rep_p = stream_sub.add_parser("replay", help="Replay a PGN as a live game (offline demo)")
    rep_p.add_argument("--pgn", required=True)
    rep_p.add_argument("--speed", type=float, default=0.5, help="Seconds between moves")
    rep_p.add_argument("--db", default="data/live_game_scores.db")
    rep_p.add_argument("--model", default=None)
    rep_p.add_argument("--bus", choices=["memory", "kafka"], default="memory")
    rep_p.add_argument("--bootstrap", default="localhost:9092")
    rep_p.add_argument("--topic", default="chess_game_moves")
    prod_p = stream_sub.add_parser("producer", help="Publish live Lichess TV moves to Kafka")
    prod_p.add_argument("--bootstrap", default="localhost:9092")
    prod_p.add_argument("--topic", default="chess_game_moves")
    prod_p.add_argument("--max-events", type=int, default=None)
    cons_p = stream_sub.add_parser("consumer", help="Consume moves from Kafka and score them")
    cons_p.add_argument("--bootstrap", default="localhost:9092")
    cons_p.add_argument("--input-topic", default="chess_game_moves")
    cons_p.add_argument("--output-topic", default="blunder_risk_scores")
    cons_p.add_argument("--db", default="data/live_game_scores.db")
    cons_p.add_argument("--model", default=None)
    cons_p.add_argument("--max-messages", type=int, default=None)

    args = parser.parse_args()

    if args.subcommand == "data":
        if args.data_action == "run":
            cfg = load_data_config(args.config)
            run_pipeline(
                config=cfg,
                source=args.source,
                target_positions=args.max_positions,
                reset_state=args.reset,
            )
        elif args.data_action == "report":
            cfg = load_data_config(args.config)
            df = read_dataset_as_dataframe(cfg.output_parquet_dir)
            save_data_quality_report(
                df,
                md_path=cfg.quality_report_md,
                json_path=cfg.quality_report_json,
            )
            print(f"Report saved to {cfg.quality_report_md}")
        else:
            data_parser.print_help()
    elif args.subcommand == "features":
        if args.feat_action == "extract":
            pipeline = FeaturePipeline(
                include_eval_before=not args.no_eval_before,
                num_workers=args.workers,
            )
            summary = pipeline.process_and_save(
                input_parquet_dir=args.input,
                output_parquet_dir=args.output,
            )
            print(f"Features saved to {args.output}. Extracted {summary['feature_count']} features.")
        else:
            feat_parser.print_help()
    elif args.subcommand == "model":
        if args.model_action == "train":
            import logging

            from blunder_radar.config import load_model_config
            from blunder_radar.modeling.train import train_all

            logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
            result = train_all(
                load_model_config(args.config),
                features_path=args.features,
                quick=args.quick,
                n_trials=args.trials,
            )
            print(f"Training complete. Deployed: {result['summary']['deployed']}")
        else:
            model_parser.print_help()
    elif args.subcommand == "serve":
        _run_serve(args, serve_parser)
    elif args.subcommand == "stream":
        _run_stream(args, stream_parser)
    else:
        parser.print_help()


def _run_serve(args, serve_parser) -> None:
    import os

    if args.model:
        os.environ["BLUNDER_RADAR_MODEL"] = args.model
    if args.serve_action == "api":
        import uvicorn

        try:
            uvicorn.run("blunder_radar.serving.api:app", host=args.host, port=args.port)
        except KeyboardInterrupt:
            print("\nAPI stopped.")
    elif args.serve_action == "dashboard":
        import importlib.util
        import subprocess
        import sys

        # Locate the script WITHOUT importing it: importing would execute the Streamlit
        # page outside `streamlit run` and spam "missing ScriptRunContext" warnings.
        spec = importlib.util.find_spec("blunder_radar.app.dashboard")
        if spec is None or spec.origin is None:
            raise SystemExit("Could not locate the dashboard module")
        try:
            subprocess.run(  # noqa: S603
                [sys.executable, "-m", "streamlit", "run", spec.origin,
                 "--server.port", str(args.port)],
                check=False,
            )
        except KeyboardInterrupt:
            print("\nDashboard stopped.")
    else:
        serve_parser.print_help()


def _run_stream(args, stream_parser) -> None:
    from blunder_radar.serving.scorer import BlunderScorer
    from blunder_radar.streaming import kafka_io
    from blunder_radar.streaming.replay import replay
    from blunder_radar.streaming.store import ScoreStore
    from blunder_radar.streaming.worker import ScoringWorker

    if args.stream_action == "replay":
        events = replay(args.pgn, speed_seconds=args.speed if args.bus == "memory" else 0.0)
        if args.bus == "kafka":
            n = kafka_io.publish_events(events, args.bootstrap, args.topic)
            print(f"Published {n} events to {args.topic}")
            return
        worker = ScoringWorker(BlunderScorer.from_paths(args.model), ScoreStore(args.db))
        for result in kafka_io.run_in_memory(events, worker):
            print(f"{result['game_id']} ply {result['ply']:>3} {result['side_to_move']:<5} "
                  f"{result['probability'] * 100:5.1f}%  {result['risk_band']}")
    elif args.stream_action == "producer":
        from blunder_radar.streaming.lichess import stream_tv_events

        n = kafka_io.publish_events(
            stream_tv_events(max_events=args.max_events), args.bootstrap, args.topic
        )
        print(f"Published {n} events")
    elif args.stream_action == "consumer":
        worker = ScoringWorker(BlunderScorer.from_paths(args.model), ScoreStore(args.db))
        n = kafka_io.consume_and_score(
            worker, args.bootstrap, args.input_topic, args.output_topic,
            max_messages=args.max_messages,
        )
        print(f"Scored {n} events")
    else:
        stream_parser.print_help()


if __name__ == "__main__":
    main()
