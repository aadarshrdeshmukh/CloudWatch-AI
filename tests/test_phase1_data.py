import config
from data.generate_data import generate


def test_volume_calculations():
    v = config.volume_calculations()
    assert v["metrics_per_cycle"] == 30_000
    assert v["cycles_per_server_per_day"] == 288
    assert v["readings_per_day"] == 8_640_000
    assert v["readings_per_server_per_day"] == 1728
    assert v["readings_per_year"] == 3_153_600_000
    assert v["servers_per_customer"] == 25


def test_generate_shape_quality_and_seed():
    a = generate(n_servers=6, days=10, n_customers=2)
    b = generate(n_servers=6, days=10, n_customers=2)
    assert len(a) == 6 * 10 * 288
    assert not a[config.METRICS].isna().any().any()
    assert 0.003 < a.is_anomaly.mean() < 0.05
    assert a.equals(b)
    assert set(a.anomaly_type[a.is_anomaly]) <= {"cpu_spike", "memory_leak", "disk_filling", "network_surge",
                                                  "latency_degradation", "multi_metric_failure"}
