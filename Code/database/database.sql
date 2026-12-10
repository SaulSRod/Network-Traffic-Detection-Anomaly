-- Preserve the two official UNSW-NB15 partitions.
CREATE TABLE IF NOT EXISTS network_traffic (
    dataset_split TEXT NOT NULL CHECK (dataset_split IN ('train', 'test')),
    id BIGINT NOT NULL,
    dur DOUBLE PRECISION NOT NULL,
    proto TEXT NOT NULL,
    service TEXT NOT NULL,
    state TEXT NOT NULL,
    spkts BIGINT NOT NULL,
    dpkts BIGINT NOT NULL,
    sbytes BIGINT NOT NULL,
    dbytes BIGINT NOT NULL,
    rate DOUBLE PRECISION NOT NULL,
    sttl BIGINT NOT NULL,
    dttl BIGINT NOT NULL,
    sload DOUBLE PRECISION NOT NULL,
    dload DOUBLE PRECISION NOT NULL,
    sloss BIGINT NOT NULL,
    dloss BIGINT NOT NULL,
    sinpkt DOUBLE PRECISION NOT NULL,
    dinpkt DOUBLE PRECISION NOT NULL,
    sjit DOUBLE PRECISION NOT NULL,
    djit DOUBLE PRECISION NOT NULL,
    swin BIGINT NOT NULL,
    stcpb BIGINT NOT NULL,
    dtcpb BIGINT NOT NULL,
    dwin BIGINT NOT NULL,
    tcprtt DOUBLE PRECISION NOT NULL,
    synack DOUBLE PRECISION NOT NULL,
    ackdat DOUBLE PRECISION NOT NULL,
    smean BIGINT NOT NULL,
    dmean BIGINT NOT NULL,
    trans_depth BIGINT NOT NULL,
    response_body_len BIGINT NOT NULL,
    ct_srv_src BIGINT NOT NULL,
    ct_state_ttl BIGINT NOT NULL,
    ct_dst_ltm BIGINT NOT NULL,
    ct_src_dport_ltm BIGINT NOT NULL,
    ct_dst_sport_ltm BIGINT NOT NULL,
    ct_dst_src_ltm BIGINT NOT NULL,
    is_ftp_login BIGINT NOT NULL,
    ct_ftp_cmd BIGINT NOT NULL,
    ct_flw_http_mthd BIGINT NOT NULL,
    ct_src_ltm BIGINT NOT NULL,
    ct_srv_dst BIGINT NOT NULL,
    is_sm_ips_ports BIGINT NOT NULL,
    attack_cat TEXT NOT NULL,
    label BIGINT NOT NULL CHECK (label IN (0, 1)),
    PRIMARY KEY (dataset_split, id)
);

-- Expose the original 45 columns to the notebook.
CREATE OR REPLACE VIEW network_training AS
SELECT id, dur, proto, service, state, spkts, dpkts, sbytes, dbytes, rate, sttl, dttl, sload, dload, sloss, dloss, sinpkt, dinpkt, sjit, djit, swin, stcpb, dtcpb, dwin, tcprtt, synack, ackdat, smean, dmean, trans_depth, response_body_len, ct_srv_src, ct_state_ttl, ct_dst_ltm, ct_src_dport_ltm, ct_dst_sport_ltm, ct_dst_src_ltm, is_ftp_login, ct_ftp_cmd, ct_flw_http_mthd, ct_src_ltm, ct_srv_dst, is_sm_ips_ports, attack_cat, label
FROM network_traffic
WHERE dataset_split = 'train';

CREATE OR REPLACE VIEW network_testing AS
SELECT id, dur, proto, service, state, spkts, dpkts, sbytes, dbytes, rate, sttl, dttl, sload, dload, sloss, dloss, sinpkt, dinpkt, sjit, djit, swin, stcpb, dtcpb, dwin, tcprtt, synack, ackdat, smean, dmean, trans_depth, response_body_len, ct_srv_src, ct_state_ttl, ct_dst_ltm, ct_src_dport_ltm, ct_dst_sport_ltm, ct_dst_src_ltm, is_ftp_login, ct_ftp_cmd, ct_flw_http_mthd, ct_src_ltm, ct_srv_dst, is_sm_ips_ports, attack_cat, label
FROM network_traffic
WHERE dataset_split = 'test';

CREATE INDEX IF NOT EXISTS idx_traffic_split_label
ON network_traffic (dataset_split, label);
