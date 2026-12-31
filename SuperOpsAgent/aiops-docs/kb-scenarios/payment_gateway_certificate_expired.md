# 支付网关 SSL 证书过期故障排查手册

## 告警名称

- **告警名**: `PaymentGatewayCertificateExpiring`
- **告警级别**: 严重
- **触发条件**: 支付网关入口 HTTPS 证书剩余有效期不足 7 天，或客户端出现 `x509: certificate has expired` 报错

## 问题描述

支付网关对外提供收单接口，负载均衡器终止 TLS 后转发到后端收单服务。证书一旦过期，
所有接入方会立即收到 TLS 握手失败，表现为支付下单接口大面积超时或返回 502。
如果只监控 HTTP 状态码，负载均衡层的 TLS 失败通常不会计入后端错误率，容易被漏报。

## 常见原因

1. 证书续期任务所在主机时钟漂移，导致 ACME 客户端误判证书有效期。
2. 证书续期后未同步到所有边缘节点，部分节点仍在使用旧证书。
3. 域名备案信息或 DNS 解析指向变更，证书校验失败导致自动续期中断。
4. 中间证书链缺失，部分老版本移动端 SDK 校验证书链失败。

## 排查步骤

### 步骤 1：确认当前证书有效期

使用 `openssl s_client -connect pay-gateway.example.com:443 -servername pay-gateway.example.com | openssl x509 -noout -dates`
检查 `notBefore` 与 `notAfter`，并与各边缘节点逐一比对证书指纹。

### 步骤 2：查看证书管理器日志

检索 `cert-manager` 命名空间事件：`kubectl -n cert-manager get events --sort-by=.lastTimestamp | tail -30`，
重点关注 `FailedIssuing`、`OrderFailed` 与 `ChallengeFailed` 事件。

### 步骤 3：检查续期任务与时钟

在续期主机执行 `timedatectl status` 确认 NTP 同步状态；
在续期任务调度平台中确认最近一次续期执行结果与退出码。

### 步骤 4：检查证书链完整性

执行 `openssl s_client -showcerts -connect pay-gateway.example.com:443`，
确认返回的证书链包含根证书与中间证书，且顺序正确。

## 处置方案

1. 立即从证书管理平台下载新证书，手工更新负载均衡器证书，并刷新 CDN 边缘证书缓存。
2. 证书链缺失时，在负载均衡器中补全中间证书。
3. 修复续期主机的 NTP 配置，并把续期结果接入告警：剩余有效期低于 14 天即发送预警。
4. 在所有边缘节点增加证书有效期巡检，每日比对证书指纹一致性。

## 验证方式

- 使用 `curl -vI https://pay-gateway.example.com/health` 确认 TLS 握手成功且返回 200。
- 在监控面板确认 `tls_handshake_failure_total` 指标回落到 0。
- 模拟一笔测试支付订单，确认支付回调链路正常。
