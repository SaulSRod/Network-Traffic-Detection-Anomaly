-- Verify partition sizes and class distributions.
SELECT dataset_split, COUNT(*) AS total_records
FROM network_traffic
GROUP BY dataset_split ORDER BY dataset_split;

SELECT dataset_split, label, COUNT(*) AS total_records
FROM network_traffic
GROUP BY dataset_split, label ORDER BY dataset_split, label;

SELECT dataset_split, attack_cat, COUNT(*) AS total_records
FROM network_traffic
GROUP BY dataset_split, attack_cat ORDER BY dataset_split, total_records DESC;

-- Reproduce training-set feature comparisons.
SELECT label, AVG(dur) AS avg_duration, AVG(spkts) AS avg_source_packets,
       AVG(dpkts) AS avg_destination_packets, AVG(rate) AS avg_rate
FROM network_training GROUP BY label ORDER BY label;
