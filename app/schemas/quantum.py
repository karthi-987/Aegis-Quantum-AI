from pydantic import BaseModel, Field
from typing import Optional, Dict, Any


class QuantumCircuitSchema(BaseModel):
    """Placeholder schema for quantum circuit specification."""
    num_qubits: int = Field(..., ge=1, le=32)
    circuit_name: Optional[str] = "default_circuit"


class QuantumExecutionResponse(BaseModel):
    """Placeholder schema for quantum job execution response."""
    job_id: str
    backend: str = Field(default="simulator")
    status: str = Field(default="QUEUED")
