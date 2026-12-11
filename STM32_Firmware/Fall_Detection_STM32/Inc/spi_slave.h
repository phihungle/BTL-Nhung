#ifndef SPI_SLAVE_H
#define SPI_SLAVE_H
#include <stdint.h>
void spi_slave_init(void);
void spi_slave_update(uint32_t now);
void spi_slave_irq(void);
void spi_slave_nss_irq(void);
#endif
