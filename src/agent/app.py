"""CLI entrypoint and application bootstrap."""

import sys
from agent import __version__


def main() -> None:
    """Main entrypoint for the agent CLI."""
    # Prevent Qdrant's __del__ from erroring during Python shutdown
    try:
        from qdrant_client import QdrantClient
        QdrantClient.__del__ = lambda self: None
    except ImportError:
        pass

    try:
        _main_inner()
    except KeyboardInterrupt:
        print("\n")
        raise SystemExit(0)


def _main_inner() -> None:
    from agent.cli import parse_args, clean_argv_for_pydantic, print_help, run_use_case
    from agent.runtime.session import initialize_application, SessionManager
    
    cli_args = parse_args()
    
    if cli_args.help:
        print_help()
        return
    
    if cli_args.dspy_command:
        clean_argv_for_pydantic()
        from agent.providers.dspy.lm_adapter import get_dspy_lm
        from agent.config import Settings
        import dspy
        Settings.model_config["toml_file"] = cli_args.config_path
        settings = Settings(_cli_parse_args=False)
        dspy.configure(lm=get_dspy_lm(settings))
        
        if cli_args.dspy_command == "evaluate":
            from agent.providers.dspy.evaluate import run_evaluate
            a = cli_args.dspy_args
            run_evaluate(
                module_type=a.get("module", "predict"),
                signature=a.get("signature", "question -> answer"),
                dataset_path=a.get("dataset", ""),
                metric_name=a.get("metric", "exact_match"),
                input_keys=a.get("input_keys", "question").split(","),
                num_threads=int(a.get("threads", "1")),
            )
        elif cli_args.dspy_command == "optimize":
            from agent.providers.dspy.optimizer_factory import run_optimize
            a = cli_args.dspy_args
            run_optimize(
                module_type=a.get("module", "predict"),
                signature=a.get("signature", "question -> answer"),
                dataset_path=a.get("dataset", ""),
                optimizer_type=a.get("optimizer", "bootstrap_few_shot"),
                metric_name=a.get("metric", "answer_match"),
                input_keys=a.get("input_keys", "question").split(","),
                save_path=a.get("save_path", ""),
            )
        elif cli_args.dspy_command == "load":
            # Load and inspect a compiled program
            a = cli_args.dspy_args
            path = a.get("path", "")
            if not path:
                print("Usage: agent dspy load --path compiled/module.json")
            else:
                from agent.providers.dspy.module_factory import ModuleFactory
                module = ModuleFactory.create(a.get("module", "predict"), a.get("signature", "question -> answer"))
                module.load(path)
                print(f"✅ Loaded compiled program from {path}")
        elif cli_args.dspy_command == "extract":
            from agent.providers.dspy.extract import extract_training_data
            a = cli_args.dspy_args
            extract_training_data(
                trace_dir=a.get("trace_dir", "traces"),
                agent_name=a.get("agent", ""),
                output_path=a.get("output", ""),
            )
        else:
            print(f"Unknown dspy command: {cli_args.dspy_command}")
            print("Available: evaluate, optimize, extract, load")
        return
    
    if cli_args.use_case:
        run_use_case(cli_args.use_case)
        return
    
    # Clean argv for pydantic-settings
    clean_argv_for_pydantic()
    
    # Initialize application
    settings, skills_count, knowledge_count = initialize_application(cli_args.config_path, debug=cli_args.debug)
    
    # Check if running as single agent role
    if cli_args.agent_role:
        from agent.simple_agent import SingleAgentSession
        try:
            single_agent = SingleAgentSession(settings, cli_args.agent_role)
            
            if cli_args.chat_message:
                # Single query mode with specific agent
                response = single_agent.process_message(cli_args.chat_message)
                print(response)
            else:
                # Interactive mode with specific agent
                single_agent.start_interactive_session()
            return
        except (FileNotFoundError, ValueError) as e:
            print(f"❌ Error initializing agent role '{cli_args.agent_role}': {e}")
            return
    
    # Create session manager (orchestrator mode)
    session_manager = SessionManager(settings)
    
    if cli_args.chat_message:
        # Single query mode
        session_manager.process_single_query(
            cli_args.chat_message,
            thread_id=cli_args.thread_id,
            stream_tokens=cli_args.stream_tokens,
            debug=cli_args.debug
        )
    else:
        # Interactive mode
        session_manager.start_interactive_session(
            thread_id=cli_args.thread_id,
            stream_tokens=cli_args.stream_tokens,
            debug=cli_args.debug
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n")
        sys.exit(0)
