// Allocate a sequence number at dispatch, deliver one result per cycle.
// The consumer always accepts. The expected result may bypass storage.
localparam L=LIMIT, B=$clog2(L);
reg [B-1:0] seq_in,seq_out,seq_raw;
reg [B-1:0] serial[0:N-1];
reg [B:0] outstanding;
reg [L-1:0] saved;
reg [69:0] buffer_data[0:L-1];
wire raw_valid;
wire [59:0] raw_sums;
reg [9:0] raw_tag;
wire bypass=raw_valid && seq_raw==seq_out;
assign result=bypass || saved[seq_out];
assign {tag,sums}=bypass ? {raw_tag,raw_sums} : buffer_data[seq_out];
wire credit=outstanding<L || result;
always @(posedge clk) begin
    if(reset) begin
        seq_in<=0; seq_out<=0; seq_raw<=0; outstanding<=0; saved<=0;
    end else begin
        outstanding<=outstanding+issue-result;
        if(issue) begin
            serial[vacant]<=seq_in;
            seq_in<=seq_in+1'b1;
        end
        if(pop && term==3) seq_raw<=serial[selected];
        if(raw_valid && !bypass) begin
            buffer_data[seq_raw]<={raw_tag,raw_sums};
            saved[seq_raw]<=1;
        end
        if(result) begin
            saved[seq_out]<=0;
            seq_out<=seq_out+1'b1;
        end
    end
end
