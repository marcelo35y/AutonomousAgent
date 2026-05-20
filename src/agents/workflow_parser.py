"""WorkflowParser agent for parsing YAML workflow definitions into execution DAGs.

This agent is responsible for reading workflow YAML files, validating their
structure, resolving variable references, building the execution DAG, and
detecting issues like cycles or missing dependencies.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Optional

import yaml

from src.agents.base import BaseAgent
from src.core.dag import DAG, DAGValidationError
from src.core.events import EventBus, EventType
from src.core.memory import SharedMemory
from src.models.agent import AgentConfig, AgentType
from src.models.workflow import WorkflowDefinition, WorkflowStep


class WorkflowParserAgent(BaseAgent):
    """Agent that parses YAML workflow definitions into executable DAGs.

    Responsibilities:
    - Load and validate YAML workflow files
    - Parse into Pydantic WorkflowDefinition models
    - Build execution DAGs with proper dependency edges
    - Validate DAG structure (cycles, missing dependencies)
    - Resolve variable references and template substitutions
    - Emit workflow lifecycle events

    Attributes:
        _parsed_workflows: Cache of parsed workflow definitions.
        _dag_cache: Cache of built DAGs keyed by workflow ID.
    """

    def __init__(self, event_bus: EventBus, memory: SharedMemory) -> None:
        """Initialize the WorkflowParser agent.

        Args:
            event_bus: Shared event bus for publishing events.
            memory: Shared memory for storing parsed workflows.
        """
        config = AgentConfig(
            agent_type=AgentType.WORKFLOW_PARSER,
            name="WorkflowParser",
            description="Parses YAML workflow definitions into execution DAGs",
            max_concurrent_tasks=5,
        )
        super().__init__(config, event_bus, memory)
        self._parsed_workflows: dict[str, WorkflowDefinition] = {}
        self._dag_cache: dict[str, DAG] = {}

    async def execute(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Parse a workflow YAML file or string into a DAG.

        Args:
            input_data: Must contain either 'file_path' or 'yaml_content'.
                - file_path: Path to a YAML workflow file.
                - yaml_content: Raw YAML string to parse.
                - validate: Whether to run full validation (default True).

        Returns:
            Dictionary with 'workflow' (WorkflowDefinition dict), 'dag' (DAG info),
            'validation_errors' (list), and 'step_count' (int).
        """
        file_path = input_data.get("file_path")
        yaml_content = input_data.get("yaml_content")
        validate = input_data.get("validate", True)

        if file_path:
            yaml_content = self._load_file(file_path)

        if not yaml_content:
            raise ValueError("Either 'file_path' or 'yaml_content' must be provided")

        # Parse YAML into dictionary
        raw_data = self._parse_yaml(yaml_content)

        # Resolve variable references
        resolved_data = self._resolve_variables(raw_data)

        # Create WorkflowDefinition model
        workflow = WorkflowDefinition.model_validate(resolved_data)

        # Build the execution DAG
        dag = self._build_dag(workflow)

        # Validate if requested
        validation_errors: list[str] = []
        if validate:
            validation_errors = self._validate_workflow(workflow, dag)

        # Cache results
        self._parsed_workflows[workflow.id] = workflow
        self._dag_cache[workflow.id] = dag

        # Store in shared memory
        await self.memory.set(
            f"workflow:{workflow.id}",
            {"workflow_id": workflow.id, "step_count": len(workflow.steps)},
            namespace="parsed_workflows",
        )

        # Publish event
        await self.publish_event(EventType.WORKFLOW_STARTED, {
            "workflow_id": workflow.id,
            "workflow_name": workflow.metadata.name,
            "step_count": len(workflow.steps),
        })

        dag_info = {
            "nodes": len(dag),
            "roots": dag.get_roots(),
            "leaves": dag.get_leaves(),
            "layers": dag.get_execution_layers(),
            "has_cycle": dag.has_cycle(),
        }

        return {
            "workflow_id": workflow.id,
            "workflow_name": workflow.metadata.name,
            "step_count": len(workflow.steps),
            "dag": dag_info,
            "validation_errors": validation_errors,
            "_tokens_consumed": 0,
        }

    def _load_file(self, file_path: str) -> str:
        """Load YAML content from a file.

        Args:
            file_path: Path to the YAML file.

        Returns:
            String content of the file.

        Raises:
            FileNotFoundError: If the file doesn't exist.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Workflow file not found: {file_path}")
        return path.read_text()

    def _parse_yaml(self, yaml_content: str) -> dict[str, Any]:
        """Parse YAML string into a Python dictionary.

        Args:
            yaml_content: Raw YAML string.

        Returns:
            Parsed dictionary.

        Raises:
            ValueError: If the YAML is invalid.
        """
        try:
            data = yaml.safe_load(yaml_content)
            if not isinstance(data, dict):
                raise ValueError("Workflow YAML must be a mapping")
            return data
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML: {e}")

    def _resolve_variables(self, data: dict[str, Any]) -> dict[str, Any]:
        """Resolve variable references within the workflow definition.

        Replaces ${var_name} placeholders with values from the workflow's
        variables section.

        Args:
            data: The raw workflow dictionary.

        Returns:
            Dictionary with resolved variable references.
        """
        variables = data.get("variables", {})
        resolved = self._deep_resolve(data, variables)
        return resolved

    def _deep_resolve(self, obj: Any, variables: dict[str, Any]) -> Any:
        """Recursively resolve variable references in a data structure.

        Args:
            obj: The object to resolve (dict, list, or string).
            variables: Dictionary of variable names to values.

        Returns:
            Resolved object with variables substituted.
        """
        if isinstance(obj, str):
            for var_name, var_value in variables.items():
                placeholder = f"${{{var_name}}}"
                if placeholder in obj:
                    obj = obj.replace(placeholder, str(var_value))
            return obj
        elif isinstance(obj, dict):
            return {k: self._deep_resolve(v, variables) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._deep_resolve(item, variables) for item in obj]
        return obj

    def _build_dag(self, workflow: WorkflowDefinition) -> DAG:
        """Build an execution DAG from a workflow definition.

        Creates nodes for each step and edges for each dependency relationship.

        Args:
            workflow: The parsed workflow definition.

        Returns:
            DAG object representing the workflow's execution order.
        """
        dag = DAG()

        # Add all step nodes
        for step in workflow.steps:
            dag.add_node(
                node_id=step.id,
                name=step.name,
                data={"step_type": step.step_type.value, "config": step.config},
                metadata={"priority": step.priority},
            )

        # Add dependency edges
        for step in workflow.steps:
            for dep_id in step.dependencies:
                if dep_id in dag:
                    dag.add_edge(dep_id, step.id)
                else:
                    self.logger.warning(f"Step '{step.id}' depends on non-existent step '{dep_id}'")

        return dag

    def _validate_workflow(self, workflow: WorkflowDefinition, dag: DAG) -> list[str]:
        """Validate a workflow definition and its DAG structure.

        Checks for cycles, missing dependencies, duplicate IDs, and
        other structural issues.

        Args:
            workflow: The workflow definition to validate.
            dag: The built DAG.

        Returns:
            List of validation error messages (empty if valid).
        """
        errors: list[str] = []

        # Check DAG structure
        dag_errors = dag.validate()
        errors.extend(dag_errors)

        # Check for duplicate step IDs
        step_ids = [s.id for s in workflow.steps]
        seen = set()
        for sid in step_ids:
            if sid in seen:
                errors.append(f"Duplicate step ID: '{sid}'")
            seen.add(sid)

        # Check that all dependencies reference existing steps
        step_id_set = set(step_ids)
        for step in workflow.steps:
            for dep in step.dependencies:
                if dep not in step_id_set:
                    errors.append(f"Step '{step.id}' depends on non-existent step '{dep}'")

        # Validate step configurations
        for step in workflow.steps:
            if step.step_type.value == "llm_call" and not step.prompt:
                errors.append(f"LLM step '{step.id}' requires a 'prompt' field")
            if step.step_type.value == "tool_call" and not step.tool_name:
                errors.append(f"Tool step '{step.id}' requires a 'tool_name' field")

        return errors

    def get_parsed_workflow(self, workflow_id: str) -> Optional[WorkflowDefinition]:
        """Retrieve a cached parsed workflow by ID.

        Args:
            workflow_id: The workflow identifier.

        Returns:
            WorkflowDefinition if found in cache, None otherwise.
        """
        return self._parsed_workflows.get(workflow_id)

    def get_dag(self, workflow_id: str) -> Optional[DAG]:
        """Retrieve a cached DAG by workflow ID.

        Args:
            workflow_id: The workflow identifier.

        Returns:
            DAG if found in cache, None otherwise.
        """
        return self._dag_cache.get(workflow_id)

    def clear_cache(self) -> int:
        """Clear all cached workflows and DAGs.

        Returns:
            Number of entries cleared.
        """
        count = len(self._parsed_workflows)
        self._parsed_workflows.clear()
        self._dag_cache.clear()
        return count
