#ifndef DRV_SIM_AT_H
#define DRV_SIM_AT_H

#include <stdint.h>

typedef enum
{
    SMS_STATUS_IDLE = 0U,
    SMS_STATUS_BUSY = 1U,
    SMS_STATUS_DONE_OK = 2U,
    SMS_STATUS_DONE_FAIL = 3U
} sms_status_t;

void drv_sim_at_init(uint32_t now_ms);
void drv_sim_at_usart1_isr(void);
void drv_sim_at_poll(uint32_t now_ms);

uint8_t drv_sim_at_request_alert_sms(uint8_t sms_index, uint32_t elapsed_sec, uint32_t now_ms);
uint8_t drv_sim_at_request_recovery_sms(uint32_t now_ms);
void drv_sim_at_cancel_sms(void);

sms_status_t drv_sim_at_get_sms_status(void);
void drv_sim_at_clear_sms_done(void);
uint8_t drv_sim_at_is_sim_ok(void);
uint8_t drv_sim_at_take_remote_ack(void);

#endif /* DRV_SIM_AT_H */
