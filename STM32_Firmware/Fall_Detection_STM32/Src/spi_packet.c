#include "spi_packet.h"
#include <stddef.h>
uint8_t crc8_calculate(const uint8_t *data, uint16_t length)
{
    uint32_t crc = 0U;
    for (uint16_t i = 0U; i < length; ++i)
    {
        crc ^= data[i];
        for (uint8_t j = 0U; j < 8U; ++j)
        {
            crc = ((crc << 1U) ^ (((crc & 128U) != 0U) ? 7U : 0U)) & 255U;
        }
    }
    return (uint8_t)crc;
}
bool decode_packet(const uint8_t *buffer, FallPacket *packet)
{
    bool ok = false;
    if ((buffer != NULL) && (packet != NULL))
    {
        if ((buffer[0] == 0xA5U) && (buffer[5] == 0x5AU) && (buffer[4] == crc8_calculate(buffer, 4U)))
        {
            ok = ((buffer[1] == CMD_HEARTBEAT) && (buffer[2] <= 2U)) ||
                 ((buffer[1] == CMD_FALL) && (buffer[2] >= 1U) && (buffer[2] <= 15U)) ||
                 (((buffer[1] == CMD_UP) || (buffer[1] == CMD_SELFTEST)) && (buffer[2] == 0U));
            if (ok) { packet->cmd = buffer[1]; packet->arg = buffer[2]; packet->seq = buffer[3]; }
        }
    }
    return ok;
}
void encode_response(uint8_t *buffer, uint8_t state, uint8_t flags, uint8_t seq)
{
    buffer[0] = 0x5AU; buffer[1] = state; buffer[2] = flags; buffer[3] = seq;
    buffer[4] = crc8_calculate(buffer, 4U); buffer[5] = 0xA5U;
}
