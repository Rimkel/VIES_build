import argparse, json, time, sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="VIES 视频处理工作台")
    parser.add_argument("--config", help="自定义 app.yaml")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("methods", help="列出方法和参数")
    p = sub.add_parser("inspect", help="检查视频或图像序列")
    p.add_argument("source")
    p.add_argument("--fps", default="25")
    p = sub.add_parser("run", help="执行 JobRequest JSON")
    p.add_argument("request")
    args = parser.parse_args()
    from .backend.config import Config

    cfg = Config(args.config)
    if args.command == "methods":
        print(json.dumps(cfg.list_methods(), ensure_ascii=False, indent=2))
        return
    if args.command == "inspect":
        from .backend.media import inspect_media

        print(
            json.dumps(
                inspect_media(args.source, args.fps, cfg, count_frames=True).to_dict(),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "run":
        from .backend.service import BackendService, TERMINAL
        from .backend.contracts import JobRequest

        service = BackendService(
            cfg,
            lambda e: print(json.dumps(e.to_dict(), ensure_ascii=False), flush=True),
        )
        request = JobRequest.from_dict(json.loads(Path(args.request).read_text()))
        if not request.device:
            request.device = cfg.data["runtime"]["device"]
        job = service.submit_job(request)
        try:
            while service.jobs[job]["status"] not in TERMINAL:
                time.sleep(0.2)
        except KeyboardInterrupt:
            service.cancel_job(job)
        finally:
            service.close()
        sys.exit(0 if service.jobs[job]["status"] == "completed" else 1)
    from .frontend.app import run

    run(cfg)


if __name__ == "__main__":
    main()
