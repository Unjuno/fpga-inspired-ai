// Fall-through FIFO. Full queues accept a replacement on a simultaneous pop.
module head #(parameter DEPTH=6, RING=0)(
    input clk,input reset,input valid,input first,input last,
    input [31:0] din,output ready,output [31:0] bus,output result,output [59:0] sums);
localparam W=$clog2(DEPTH+1);
reg [W-1:0] count;
wire [33:0] incoming={first,last,din};
wire [33:0] front;
wire empty=count==0;
wire available=!empty || valid;
wire consume;
assign ready=!reset && (count<DEPTH || consume);
wire push=valid && ready && !(empty && consume);
wire pop=!empty && consume;
wire [33:0] word=empty ? incoming : front;
always @(posedge clk) begin
    if(reset) count<=0;
    else if(push && !pop) count<=count+1;
    else if(pop && !push) count<=count-1;
end
reg [33:0] mem[0:DEPTH-1];
generate if(RING) begin: ring
    reg [W-1:0] rd,wr;
    assign front=mem[rd];
    always @(posedge clk) begin
        if(reset) begin rd<=0; wr<=0; end
        else begin
            if(push) begin
                mem[wr]<=incoming;
                wr<=(wr==DEPTH-1) ? 0 : wr+1;
            end
            if(pop) rd<=(rd==DEPTH-1) ? 0 : rd+1;
        end
    end
end else begin: shift
    integer i;
    assign front=mem[0];
    always @(posedge clk) begin
        if(pop) for(i=0;i<DEPTH-1;i=i+1) mem[i]<=mem[i+1];
        if(push) mem[count-pop]<=incoming;
    end
end endgenerate
core engine(clk,reset,available,word[33],word[32],word[31:0],consume,bus,result,sums);
endmodule
