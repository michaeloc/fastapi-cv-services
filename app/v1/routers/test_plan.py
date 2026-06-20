import json
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from v1.services.testplan_agent_service import (
    build_agent,
    evaluate_task,
    generate_acceptance_criteria,
    generate_definition_of_done,
    generate_deployment_checklist,
    generate_test_plan,
    generate_test_scenarios,
    generate_test_strategy,
    fix_json_string,
    get_only_json
)


router_test_plan = APIRouter(prefix="/test-plan")


class StandardResponse(BaseModel):
    status: int = 200
    message: str = "success"
    data: Any = None


def _parse_agent_response(result: Any) -> Any:
    if isinstance(result, str):
        try:
            return json.loads(result)
        except json.JSONDecodeError:
            return {"raw_response": result}
    return result

def clean_output(result):
    if isinstance(result, dict):
        result = json.dumps(result, ensure_ascii=False, indent=2)
    result = get_only_json(result)
    result_eval = fix_json_string(result)
    parsed = json.loads(result_eval)
    parsed_str = json.dumps(parsed, indent=2, ensure_ascii=False)
    return parsed_str

def _run_generation_step(generator, task: dict[str, Any]) -> StandardResponse:
    try:
        agent = build_agent()
        result = generator(agent, task)
        result = clean_output(result)
        return StandardResponse(
            status=200,
            message="success",
            data=json.loads(result),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router_test_plan.post("/strategy", response_model=StandardResponse)
async def create_test_strategy(task: dict[str, Any]):
    return _run_generation_step(generate_test_strategy, task)


@router_test_plan.post("/evaluate", response_model=StandardResponse)
async def evaluate_test_plan_task(task: dict[str, Any]):
    return _run_generation_step(evaluate_task, task)


@router_test_plan.post("/acceptance-criteria", response_model=StandardResponse)
async def create_acceptance_criteria(task: dict[str, Any]):
    return _run_generation_step(generate_acceptance_criteria, task)


@router_test_plan.post("/definition-of-done", response_model=StandardResponse)
async def create_definition_of_done(task: dict[str, Any]):
    return _run_generation_step(generate_definition_of_done, task)


@router_test_plan.post("/plan", response_model=StandardResponse)
async def create_test_plan(task: dict[str, Any]):
    return _run_generation_step(generate_test_plan, task)


@router_test_plan.post("/scenarios", response_model=StandardResponse)
async def create_test_scenarios(task: dict[str, Any]):
    return _run_generation_step(generate_test_scenarios, task)


@router_test_plan.post("/deployment-checklist", response_model=StandardResponse)
async def create_deployment_checklist(task: dict[str, Any]):
    return _run_generation_step(generate_deployment_checklist, task)
