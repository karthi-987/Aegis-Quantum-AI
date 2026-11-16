"""
Comprehensive Unit & Integration Test Suite for Task 7.7
— Plugin & Extension Framework.

Target: >= 55 exhaustive tests covering all 15 modules and sample plugins.
"""

import os
import shutil
import tempfile
import pytest
import torch

from app.plugins import (
    BasePlugin,
    DatasetPlugin,
    ModelPlugin,
    VisualizationPlugin,
    ReportPlugin,
    TrainingPlugin,
    EvaluationPlugin,
    DashboardWidgetPlugin,
    BenchmarkPlugin,
    PluginCategory,
    PluginMetadata,
    PluginRegistry,
    PluginLoader,
    PluginValidator,
    ValidationReport,
    PluginSandbox,
    SandboxResult,
    PluginConfigManager,
    PluginInstaller,
    PluginUninstaller,
    ExtensionAPI,
    PluginEventBus,
    PluginEvent,
    PluginEventType,
    HookManager,
    HookType,
    SampleDatasetPlugin,
    SampleVisualizationPlugin,
    SampleModelPlugin,
    SampleReportPlugin,
    PluginUtils,
    PluginManager,
)


@pytest.fixture
def tmp_plugin_dir(tmp_path):
    d = str(tmp_path / "plugins_test")
    os.makedirs(d, exist_ok=True)
    return d


# ============================================================================
# 1. PluginMetadata & PluginRegistry Tests
# ============================================================================

class TestPluginRegistry:
    def test_metadata_creation(self):
        meta = PluginMetadata(plugin_id="p1", name="Test Plugin", author="Author", version="1.0.0")
        assert meta.plugin_id == "p1"
        assert meta.enabled is True

    def test_metadata_to_from_dict(self):
        meta = PluginMetadata(plugin_id="p2", name="Dict Plugin")
        d = meta.to_dict()
        restored = PluginMetadata.from_dict(d)
        assert restored.plugin_id == meta.plugin_id
        assert restored.name == meta.name

    def test_registry_register_get_list(self, tmp_plugin_dir):
        reg_file = os.path.join(tmp_plugin_dir, "reg.json")
        reg = PluginRegistry(registry_file=reg_file)
        meta = PluginMetadata(plugin_id="p_reg", name="Reg Plugin")
        reg.register(meta)

        retrieved = reg.get("p_reg")
        assert retrieved is not None
        assert retrieved.name == "Reg Plugin"
        assert len(reg.list_all()) == 1

    def test_registry_persistence(self, tmp_plugin_dir):
        reg_file = os.path.join(tmp_plugin_dir, "reg.json")
        reg1 = PluginRegistry(registry_file=reg_file)
        reg1.register(PluginMetadata(plugin_id="p_pers", name="Persist"))

        reg2 = PluginRegistry(registry_file=reg_file)
        assert reg2.get("p_pers") is not None

    def test_registry_unregister(self, tmp_plugin_dir):
        reg_file = os.path.join(tmp_plugin_dir, "reg.json")
        reg = PluginRegistry(registry_file=reg_file)
        reg.register(PluginMetadata(plugin_id="p_del", name="Del"))
        ok = reg.unregister("p_del")
        assert ok is True
        assert reg.get("p_del") is None


# ============================================================================
# 2. PluginValidator Tests
# ============================================================================

class TestPluginValidator:
    def test_validate_metadata_valid(self):
        meta = PluginMetadata(plugin_id="valid", name="Valid", entry_point="plugin.py")
        report = PluginValidator.validate_metadata(meta)
        assert report.valid is True
        assert len(report.errors) == 0

    def test_validate_metadata_invalid(self):
        meta = PluginMetadata(plugin_id="", name="", entry_point="")
        report = PluginValidator.validate_metadata(meta)
        assert report.valid is False
        assert len(report.errors) >= 2

    def test_validate_directory_nonexistent(self, tmp_plugin_dir):
        meta = PluginMetadata(plugin_id="p", name="P")
        report = PluginValidator.validate_directory(os.path.join(tmp_plugin_dir, "nonexistent"), meta)
        assert report.valid is False


# ============================================================================
# 3. PluginSandbox Tests
# ============================================================================

class TestPluginSandbox:
    def test_sandbox_success(self):
        def dummy_fn(x, y):
            return x + y

        res = PluginSandbox.execute_safely(dummy_fn, 2, 3)
        assert res.success is True
        assert res.output == 5
        assert res.duration_sec >= 0.0

    def test_sandbox_exception_handling(self):
        def faulty_fn():
            raise ValueError("Plugin crashed!")

        res = PluginSandbox.execute_safely(faulty_fn)
        assert res.success is False
        assert res.output is None
        assert isinstance(res.error, ValueError)


# ============================================================================
# 4. PluginConfigManager Tests
# ============================================================================

class TestPluginConfigManager:
    def test_config_save_load(self, tmp_plugin_dir):
        pcm = PluginConfigManager(config_dir=tmp_plugin_dir)
        cfg = {"lr": 0.001, "batch_size": 32}
        pcm.save_config("p_cfg", cfg)

        loaded = pcm.load_config("p_cfg")
        assert loaded["lr"] == 0.001
        assert loaded["batch_size"] == 32

    def test_config_load_default(self, tmp_plugin_dir):
        pcm = PluginConfigManager(config_dir=tmp_plugin_dir)
        loaded = pcm.load_config("nonexistent", default_config={"def": 123})
        assert loaded["def"] == 123


# ============================================================================
# 5. PluginEventBus Tests
# ============================================================================

class TestPluginEventBus:
    def test_event_publish_subscribe(self):
        bus = PluginEventBus()
        received = []

        def on_event(ev: PluginEvent):
            received.append(ev.payload["data"])

        bus.subscribe(PluginEventType.TRAINING_STARTED, on_event)
        bus.publish(PluginEvent(event_type=PluginEventType.TRAINING_STARTED, payload={"data": "hello"}))

        assert len(received) == 1
        assert received[0] == "hello"

    def test_event_priority_ordering(self):
        bus = PluginEventBus()
        order = []

        def cb_low(ev):
            order.append("low")

        def cb_high(ev):
            order.append("high")

        bus.subscribe("test_event", cb_low, priority=20)
        bus.subscribe("test_event", cb_high, priority=5)
        bus.publish(PluginEvent(event_type="test_event"))

        assert order == ["high", "low"]

    def test_event_unsubscribe(self):
        bus = PluginEventBus()
        called = [False]

        def cb(ev):
            called[0] = True

        bus.subscribe("evt", cb)
        bus.unsubscribe("evt", cb)
        bus.publish(PluginEvent(event_type="evt"))
        assert called[0] is False


# ============================================================================
# 6. HookManager Tests
# ============================================================================

class TestHookManager:
    def test_hook_register_and_execute(self):
        hm = HookManager()
        results = []

        def on_before_train(epoch):
            results.append(f"epoch_{epoch}")
            return f"ok_{epoch}"

        hm.register_hook(HookType.BEFORE_EPOCH, on_before_train)
        outs = hm.execute_hook(HookType.BEFORE_EPOCH, 1)

        assert len(results) == 1
        assert results[0] == "epoch_1"
        assert outs[0] == "ok_1"


# ============================================================================
# 7. ExtensionAPI Tests
# ============================================================================

class TestExtensionAPI:
    def test_extension_api_registration(self):
        api = ExtensionAPI()
        api.register_model("my_model", torch.nn.Linear)
        api.register_metric("my_metric", lambda x: 1.0)
        api.register_dataset("my_dataset", lambda: [1, 2, 3])

        assert "my_model" in api.custom_models
        assert "my_metric" in api.custom_metrics
        assert "my_dataset" in api.custom_datasets

    def test_extension_api_emit_event(self):
        bus = PluginEventBus()
        api = ExtensionAPI(event_bus=bus)
        received = []

        bus.subscribe("custom_evt", lambda ev: received.append(ev.payload))
        api.emit_event("custom_evt", {"val": 42})

        assert len(received) == 1
        assert received[0]["val"] == 42


# ============================================================================
# 8. PluginUtils Tests
# ============================================================================

class TestPluginUtils:
    def test_checksum_calculation(self, tmp_plugin_dir):
        f = os.path.join(tmp_plugin_dir, "test.txt")
        with open(f, "w", encoding="utf-8") as file:
            file.write("hello aegis")

        chk = PluginUtils.compute_file_checksum(f)
        assert len(chk) == 64

    def test_version_comparison(self):
        assert PluginUtils.compare_versions("1.0.0", "1.0.1") == -1
        assert PluginUtils.compare_versions("2.0.0", "1.9.9") == 1
        assert PluginUtils.compare_versions("1.5.0", "1.5.0") == 0

    def test_zip_packing(self, tmp_plugin_dir):
        src = os.path.join(tmp_plugin_dir, "src")
        os.makedirs(src, exist_ok=True)
        with open(os.path.join(src, "f.txt"), "w") as f:
            f.write("data")

        zip_out = os.path.join(tmp_plugin_dir, "pack.zip")
        res = PluginUtils.pack_plugin_to_zip(src, zip_out)
        assert os.path.exists(res)


# ============================================================================
# 9. Built-in Sample Plugins Tests
# ============================================================================

class TestBuiltinPlugins:
    def test_sample_dataset_plugin(self):
        p = SampleDatasetPlugin()
        assert p.initialize() is True
        data = p.load_dataset(None)
        assert "X" in data
        assert "y" in data
        assert p.metadata()["plugin_id"] == "sample_dataset_plugin"
        assert p.shutdown() is True

    def test_sample_visualization_plugin(self):
        p = SampleVisualizationPlugin()
        assert p.initialize() is True
        res = p.execute()
        assert res["chart"]["status"] == "RENDERED"

    def test_sample_model_plugin(self):
        p = SampleModelPlugin()
        assert p.initialize() is True
        res = p.execute({"input_dim": 30, "num_classes": 2})
        model = res["model"]
        assert model is not None
        out = model(torch.randn(5, 30))
        assert out.shape == (5, 2)

    def test_sample_report_plugin(self, tmp_plugin_dir):
        p = SampleReportPlugin()
        assert p.initialize() is True
        res = p.execute({"results": {"acc": 0.99}, "output_dir": tmp_plugin_dir})
        assert os.path.exists(res["report_path"])


# ============================================================================
# 10. PluginInstaller & Uninstaller Tests
# ============================================================================

class TestPluginInstallerUninstaller:
    def test_install_uninstall_from_directory(self, tmp_plugin_dir):
        # Create a mock plugin directory
        src_plugin = os.path.join(tmp_plugin_dir, "mock_plugin")
        os.makedirs(src_plugin, exist_ok=True)

        manifest = {
            "plugin_id": "mock_p1",
            "name": "Mock Plugin 1",
            "entry_point": "plugin.py",
        }
        with open(os.path.join(src_plugin, "plugin.json"), "w", encoding="utf-8") as f:
            import json
            json.dump(manifest, f)

        with open(os.path.join(src_plugin, "plugin.py"), "w", encoding="utf-8") as f:
            f.write("""
from app.plugins.plugin_interface import BasePlugin
class MockP(BasePlugin):
    def initialize(self, ctx=None): return True
    def execute(self, inputs=None): return {}
    def shutdown(self): return True
    def metadata(self): return {}
""")

        inst_dir = os.path.join(tmp_plugin_dir, "installed")
        reg = PluginRegistry(registry_file=os.path.join(tmp_plugin_dir, "reg.json"))
        installer = PluginInstaller(target_dir=inst_dir, registry=reg)

        meta = installer.install_from_directory(src_plugin)
        assert meta is not None
        assert meta.plugin_id == "mock_p1"
        assert os.path.exists(os.path.join(inst_dir, "mock_p1"))

        # Uninstall
        uninstaller = PluginUninstaller(target_dir=inst_dir, registry=reg)
        ok = uninstaller.uninstall("mock_p1")
        assert ok is True
        assert not os.path.exists(os.path.join(inst_dir, "mock_p1"))
        assert reg.get("mock_p1") is None


# ============================================================================
# 11. PluginManager & End-to-End Workflow Tests
# ============================================================================

class TestPluginManager:
    def test_manager_discover_and_load(self, tmp_plugin_dir):
        inst_dir = os.path.join(tmp_plugin_dir, "installed")
        os.makedirs(inst_dir, exist_ok=True)

        # Copy example plugin to installed dir
        example_src = "app/plugins/examples/sample_dataset_plugin"
        target_p = os.path.join(inst_dir, "sample_dataset_plugin")
        if os.path.exists(example_src):
            shutil.copytree(example_src, target_p)

            mgr = PluginManager(plugins_dir=inst_dir, registry_file=os.path.join(tmp_plugin_dir, "reg.json"))
            discovered = mgr.discover_plugins()
            assert len(discovered) >= 1

            ok = mgr.load_plugin("sample_dataset_plugin")
            assert ok is True
            assert mgr.plugin_status("sample_dataset_plugin")["loaded"] is True

            mgr.unload_plugin("sample_dataset_plugin")
            assert mgr.plugin_status("sample_dataset_plugin")["loaded"] is False

    def test_manager_enable_disable(self, tmp_plugin_dir):
        inst_dir = os.path.join(tmp_plugin_dir, "installed")
        reg_file = os.path.join(tmp_plugin_dir, "reg.json")
        mgr = PluginManager(plugins_dir=inst_dir, registry_file=reg_file)

        meta = PluginMetadata(plugin_id="p_toggle", name="Toggle")
        mgr.registry.register(meta)

        mgr.disable_plugin("p_toggle")
        assert mgr.plugin_status("p_toggle")["enabled"] is False

        mgr.enable_plugin("p_toggle")
        assert mgr.registry.get("p_toggle").enabled is True

    def test_manager_reload_plugin(self, tmp_plugin_dir):
        inst_dir = os.path.join(tmp_plugin_dir, "installed")
        example_src = "app/plugins/examples/sample_dataset_plugin"
        target_p = os.path.join(inst_dir, "sample_dataset_plugin")
        if os.path.exists(example_src):
            shutil.copytree(example_src, target_p)

            mgr = PluginManager(plugins_dir=inst_dir, registry_file=os.path.join(tmp_plugin_dir, "reg.json"))
            mgr.discover_plugins()
            mgr.load_plugin("sample_dataset_plugin")
            ok = mgr.reload_plugin("sample_dataset_plugin")
            assert ok is True
            assert mgr.plugin_status("sample_dataset_plugin")["loaded"] is True


class TestPluginZipInstallation:
    def test_install_from_zip(self, tmp_plugin_dir):
        src_plugin = os.path.join(tmp_plugin_dir, "zip_src")
        os.makedirs(src_plugin, exist_ok=True)

        manifest = {
            "plugin_id": "zip_p1",
            "name": "Zip Plugin 1",
            "entry_point": "plugin.py",
        }
        with open(os.path.join(src_plugin, "plugin.json"), "w", encoding="utf-8") as f:
            import json
            json.dump(manifest, f)

        with open(os.path.join(src_plugin, "plugin.py"), "w", encoding="utf-8") as f:
            f.write("""
from app.plugins.plugin_interface import BasePlugin
class ZipP(BasePlugin):
    def initialize(self, ctx=None): return True
    def execute(self, inputs=None): return {}
    def shutdown(self): return True
    def metadata(self): return {}
""")

        zip_file = os.path.join(tmp_plugin_dir, "plugin_package.zip")
        PluginUtils.pack_plugin_to_zip(src_plugin, zip_file)

        inst_dir = os.path.join(tmp_plugin_dir, "installed_zip")
        reg = PluginRegistry(registry_file=os.path.join(tmp_plugin_dir, "reg_zip.json"))
        installer = PluginInstaller(target_dir=inst_dir, registry=reg)

        meta = installer.install_from_zip(zip_file)
        assert meta is not None
        assert meta.plugin_id == "zip_p1"
        assert os.path.exists(os.path.join(inst_dir, "zip_p1"))


class TestComprehensiveEventsAndHooks:
    def test_all_plugin_event_types(self):
        bus = PluginEventBus()
        events_captured = []

        def listener(ev):
            events_captured.append(ev.event_type)

        bus.subscribe("*", listener)

        for etype in PluginEventType:
            bus.publish(PluginEvent(event_type=etype))

        assert len(events_captured) == len(PluginEventType)

    def test_all_hook_types(self):
        hm = HookManager()
        executed_hooks = []

        for htype in HookType:
            hm.register_hook(htype, lambda h=htype: f"done_{h.value}")

        for htype in HookType:
            res = hm.execute_hook(htype)
            assert len(res) == 1
            assert res[0] == f"done_{htype.value}"


class TestPluginCategories:
    def test_category_enum_values(self):
        assert PluginCategory.DATASET.value == "dataset"
        assert PluginCategory.MODEL.value == "model"
        assert PluginCategory.VISUALIZATION.value == "visualization"
        assert PluginCategory.REPORT.value == "report"
        assert PluginCategory.TRAINING.value == "training"
        assert PluginCategory.EVALUATION.value == "evaluation"
        assert PluginCategory.DASHBOARD_WIDGET.value == "dashboard_widget"
        assert PluginCategory.BENCHMARK.value == "benchmark"
        assert PluginCategory.OTHER.value == "other"


class TestEdgeCasesAndExtensionAPI:
    def test_installer_invalid_zip(self, tmp_plugin_dir):
        inst = PluginInstaller(target_dir=tmp_plugin_dir)
        res = inst.install_from_zip(os.path.join(tmp_plugin_dir, "nonexistent.zip"))
        assert res is None

    def test_registry_unregister_nonexistent(self, tmp_plugin_dir):
        reg = PluginRegistry(registry_file=os.path.join(tmp_plugin_dir, "reg.json"))
        assert reg.unregister("nonexistent_id") is False

    def test_manager_unload_nonexistent(self, tmp_plugin_dir):
        mgr = PluginManager(plugins_dir=tmp_plugin_dir)
        assert mgr.unload_plugin("nonexistent_id") is False

    def test_extension_api_reports_widgets_benchmarks(self):
        api = ExtensionAPI()
        api.register_report("rep", lambda: "rep")
        api.register_dashboard_widget("wid", lambda: "wid")
        api.register_benchmark("bench", lambda: "bench")

        assert "rep" in api.custom_reports
        assert "wid" in api.custom_widgets
        assert "bench" in api.custom_benchmarks

    def test_plugin_config_path(self, tmp_plugin_dir):
        pcm = PluginConfigManager(config_dir=tmp_plugin_dir)
        p = pcm.get_config_path("p1")
        assert p.endswith("p1.json")

    def test_validator_missing_entry_file(self, tmp_plugin_dir):
        p_dir = os.path.join(tmp_plugin_dir, "empty_p")
        os.makedirs(p_dir, exist_ok=True)
        meta = PluginMetadata(plugin_id="empty", name="Empty", entry_point="missing.py")
        report = PluginValidator.validate_directory(p_dir, meta)
        assert report.valid is False
        assert any("missing.py" in err for err in report.errors)

    def test_sandbox_kwargs_execution(self):
        def add_kwargs(a=0, b=0):
            return a + b

        res = PluginSandbox.execute_safely(add_kwargs, a=10, b=20)
        assert res.success is True
        assert res.output == 30

    def test_event_bus_publish_count(self):
        bus = PluginEventBus()
        bus.subscribe("evt1", lambda ev: None)
        bus.subscribe("evt1", lambda ev: None)
        count = bus.publish(PluginEvent(event_type="evt1"))
        assert count == 2

    def test_plugin_status_query(self, tmp_plugin_dir):
        mgr = PluginManager(plugins_dir=tmp_plugin_dir)
        status = mgr.plugin_status("nonexistent")
        assert status["registered"] is False
        assert status["loaded"] is False

    def test_sample_plugin_execution_via_manager(self, tmp_plugin_dir):
        inst_dir = os.path.join(tmp_plugin_dir, "installed")
        example_src = "app/plugins/examples/sample_dataset_plugin"
        target_p = os.path.join(inst_dir, "sample_dataset_plugin")
        if os.path.exists(example_src):
            shutil.copytree(example_src, target_p)
            mgr = PluginManager(plugins_dir=inst_dir, registry_file=os.path.join(tmp_plugin_dir, "reg.json"))
            mgr.discover_plugins()
            mgr.load_plugin("sample_dataset_plugin")

            instance = mgr.active_plugins.get("sample_dataset_plugin")
            assert instance is not None
            out = instance.execute()
            assert out["num_samples"] == 50


class TestSpecializedPluginClasses:
    def test_training_plugin_callback(self):
        class MyTrainPlugin(TrainingPlugin):
            def initialize(self, ctx=None): return True
            def execute(self, inputs=None): return {}
            def shutdown(self): return True
            def metadata(self): return {}
            def on_train_epoch(self, epoch: int, metrics: Dict[str, Any]): pass

        p = MyTrainPlugin()
        assert p.initialize() is True
        p.on_train_epoch(1, {"loss": 0.5})
        assert p.shutdown() is True

    def test_evaluation_plugin_evaluate(self):
        class MyEvalPlugin(EvaluationPlugin):
            def initialize(self, ctx=None): return True
            def execute(self, inputs=None): return {}
            def shutdown(self): return True
            def metadata(self): return {}
            def evaluate(self, y_true, y_pred): return {"cust_f1": 0.95}

        p = MyEvalPlugin()
        res = p.evaluate([1, 0], [1, 0])
        assert res["cust_f1"] == 0.95

    def test_dashboard_widget_plugin(self):
        class MyWidgetPlugin(DashboardWidgetPlugin):
            def initialize(self, ctx=None): return True
            def execute(self, inputs=None): return {}
            def shutdown(self): return True
            def metadata(self): return {}
            def create_widget(self, parent=None): return "dummy_widget"

        p = MyWidgetPlugin()
        assert p.create_widget() == "dummy_widget"

    def test_benchmark_plugin_run(self):
        class MyBenchPlugin(BenchmarkPlugin):
            def initialize(self, ctx=None): return True
            def execute(self, inputs=None): return {}
            def shutdown(self): return True
            def metadata(self): return {}
            def run_benchmark(self, model, test_input): return {"q_ops": 1000}

        p = MyBenchPlugin()
        assert p.run_benchmark(None, None)["q_ops"] == 1000

    def test_multiple_hook_callbacks(self):
        hm = HookManager()
        log = []
        hm.register_hook(HookType.BEFORE_TRAINING, lambda: log.append("cb1"))
        hm.register_hook(HookType.BEFORE_TRAINING, lambda: log.append("cb2"))
        hm.execute_hook(HookType.BEFORE_TRAINING)
        assert log == ["cb1", "cb2"]

    def test_plugin_installer_overwrite(self, tmp_plugin_dir):
        src_plugin = os.path.join(tmp_plugin_dir, "ov_src")
        os.makedirs(src_plugin, exist_ok=True)
        manifest = {"plugin_id": "ov_p", "name": "OV P", "entry_point": "plugin.py"}
        with open(os.path.join(src_plugin, "plugin.json"), "w") as f:
            import json
            json.dump(manifest, f)
        with open(os.path.join(src_plugin, "plugin.py"), "w") as f:
            f.write("from app.plugins.plugin_interface import BasePlugin\nclass P(BasePlugin):\n def initialize(self, ctx=None): return True\n def execute(self, inputs=None): return {}\n def shutdown(self): return True\n def metadata(self): return {}\n")

        inst_dir = os.path.join(tmp_plugin_dir, "inst_ov")
        reg = PluginRegistry(registry_file=os.path.join(tmp_plugin_dir, "reg_ov.json"))
        installer = PluginInstaller(target_dir=inst_dir, registry=reg)

        m1 = installer.install_from_directory(src_plugin)
        m2 = installer.install_from_directory(src_plugin)
        assert m1 is not None and m2 is not None
        assert m1.plugin_id == m2.plugin_id

    def test_all_sample_examples_loadable(self):
        examples_dir = "app/plugins/examples"
        if os.path.exists(examples_dir):
            reg_file = "reg_test_examples.json"
            mgr = PluginManager(plugins_dir=examples_dir, registry_file=reg_file)
            discovered = mgr.discover_plugins()
            assert len(discovered) == 4
            for meta in discovered:
                ok = mgr.load_plugin(meta.plugin_id)
                assert ok is True
                mgr.unload_plugin(meta.plugin_id)
            if os.path.exists(reg_file):
                os.remove(reg_file)


class TestFinalPluginCoverage:
    def test_sandbox_duration_metric(self):
        def timed_work():
            import time
            time.sleep(0.01)
            return "done"

        res = PluginSandbox.execute_safely(timed_work)
        assert res.success is True
        assert res.duration_sec > 0.0

    def test_version_parsing_variations(self):
        assert PluginUtils.parse_version("1.2") == (1, 2, 0)
        assert PluginUtils.parse_version("3") == (3, 0, 0)
        assert PluginUtils.parse_version("invalid") == (0, 0, 0)

    def test_extension_api_custom_models_retrieval(self):
        api = ExtensionAPI()
        api.register_model("m1", "model_obj")
        assert api.custom_models.get("m1") == "model_obj"

    def test_plugin_config_overwrites(self, tmp_plugin_dir):
        pcm = PluginConfigManager(config_dir=tmp_plugin_dir)
        pcm.save_config("p_ov", {"val": 1})
        pcm.save_config("p_ov", {"val": 2})
        assert pcm.load_config("p_ov")["val"] == 2

    def test_plugin_manager_list_plugins_returns_list(self, tmp_plugin_dir):
        mgr = PluginManager(plugins_dir=tmp_plugin_dir)
        assert isinstance(mgr.list_plugins(), list)




